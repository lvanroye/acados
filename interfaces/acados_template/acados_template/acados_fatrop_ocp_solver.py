#
# Copyright (c) The acados authors.
#
# This file is part of acados.
#
# Licensed under the 2-Clause BSD License.
#
"""
Native fatrop backend for acados OCPs.

Unlike `AcadosCasadiOcpSolver(ocp, solver="fatrop")`, which unrolls the whole horizon into one
CasADi NLP, this solver reuses acados' own per-model code generation (one function set per stage
type: initial / path / terminal) and evaluates it on every node from a C++ specialization of
`fatrop::NlpOcpTpl` (see fatrop_templates/acados_fatrop_nlp.hpp). Generated code size is therefore
independent of the horizon length N.

Supported (first version):
  - dynamics: DISCRETE, ERK (uniform time steps)
  - cost: LINEAR_LS, NONLINEAR_LS, EXTERNAL (initial / path / terminal)
  - constraints: bounds on x and u, linear (C, D), nonlinear h (BGH)
    rows with lb == ub become fatrop equality constraints (e.g. the initial state)
  - hessian_approx: EXACT, GAUSS_NEWTON
Not supported (yet): slacks / soft constraints, algebraic variables z, p_global, BGP / CONL.
"""

import ctypes
import copy
import os
import shutil
import subprocess
from typing import Optional

import numpy as np

from .acados_ocp import AcadosOcp
from .acados_ocp_solver import AcadosOcpSolver
from .utils import (ACADOS_INFTY, get_shared_lib, get_shared_lib_ext, get_shared_lib_prefix,
                    render_template)

_STAGE_INITIAL, _STAGE_PATH, _STAGE_TERMINAL = 0, 1, 2
_COST_TYPES = {'LINEAR_LS': 1, 'NONLINEAR_LS': 2, 'EXTERNAL': 3}

_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c_templates_tera', 'fatrop')

# fatrop's IpSolverReturnFlag
FATROP_STATUS = ['Success', 'MaxIterExceeded', 'StopAtAcceptablePoint', 'LocalInfeasibility',
                 'LineSearchFailed', 'ErrorInStepComputation', 'Unknown']


def _to_inf(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).copy()
    v[v >= ACADOS_INFTY] = np.inf
    v[v <= -ACADOS_INFTY] = -np.inf
    return v


class AcadosFatropOcpSolver:
    """
    Solve an `AcadosOcp` with fatrop, evaluating acados-generated functions stage-wise.

    :param ocp: the OCP
    :param fatrop_dir: directory containing fatropConfig.cmake (default: env FATROP_DIR, else
        CMake's default search path)
    :param fatrop_options: dict of fatrop options (e.g. {'max_iter': 100, 'tolerance': 1e-8})
    :param build: generate and compile code; if False, the library from a previous build is loaded
    """

    def __init__(self, ocp: AcadosOcp, fatrop_dir: Optional[str] = None,
                 fatrop_options: Optional[dict] = None, build: bool = True, verbose: bool = True):
        if not isinstance(ocp, AcadosOcp):
            raise TypeError('ocp should be of type AcadosOcp.')
        self.__ocp = ocp
        self.verbose = verbose
        ocp.make_consistent()
        self._check_supported()

        dims = ocp.dims
        self.N = ocp.solver_options.N_horizon
        self.exact_hessian = ocp.solver_options.hessian_approx == 'EXACT'
        self.code_export_dir = os.path.abspath(ocp.code_gen_options.code_export_directory)
        self.fatrop_dir = os.path.join(self.code_export_dir, 'fatrop')

        self._setup_stage_layout()

        gen = self._codegen_ocp()
        if not build and not AcadosOcpSolver.is_code_reuse_possible(gen, False, 0.):
            print('AcadosFatropOcpSolver: code reuse not possible, generating and building.')
            build = True
        if build:
            self._generate_code(gen)
            self._build(fatrop_dir)

        self._load_library()
        self._setup_solver_data()
        self._fn('build')(self._handle)

        opts = {'max_iter': int(ocp.solver_options.nlp_solver_max_iter)}
        if fatrop_options:
            opts.update(fatrop_options)
        for k, v in opts.items():
            self.options_set(k, v)

        self._status = None

    @property
    def ocp(self) -> AcadosOcp:
        return self.__ocp

    # ------------------------------------------------------------------ checks
    def _check_supported(self):
        ocp = self.__ocp
        dims, model, opts = ocp.dims, ocp.model, ocp.solver_options
        if opts.integrator_type not in ('DISCRETE', 'ERK'):
            raise NotImplementedError(f'AcadosFatropOcpSolver: integrator_type {opts.integrator_type} not supported, use DISCRETE or ERK.')
        if opts.integrator_type == 'ERK' and not np.allclose(opts.time_steps, opts.time_steps[0]):
            raise NotImplementedError('AcadosFatropOcpSolver: ERK requires uniform time steps.')
        if opts.hessian_approx not in ('EXACT', 'GAUSS_NEWTON'):
            raise NotImplementedError(f'AcadosFatropOcpSolver: hessian_approx {opts.hessian_approx} not supported.')
        if dims.nz > 0:
            raise NotImplementedError('AcadosFatropOcpSolver: algebraic variables z are not supported.')
        if dims.np_global > 0:
            raise NotImplementedError('AcadosFatropOcpSolver: p_global is not supported.')
        if dims.ns_0 + dims.ns + dims.ns_e > 0:
            raise NotImplementedError('AcadosFatropOcpSolver: soft constraints (slacks) are not supported.')
        if dims.nphi_0 + dims.nphi + dims.nphi_e > 0:
            raise NotImplementedError('AcadosFatropOcpSolver: BGP constraints are not supported.')
        if dims.nx_next != dims.nx:
            raise NotImplementedError('AcadosFatropOcpSolver: nx_next != nx is not supported.')
        for attr in ('cost_type_0', 'cost_type', 'cost_type_e'):
            if getattr(ocp.cost, attr) not in _COST_TYPES:
                raise NotImplementedError(f'AcadosFatropOcpSolver: {attr} = {getattr(ocp.cost, attr)} not supported.')

    # ------------------------------------------------------------------ layout
    def _stage_type(self, k: int) -> int:
        if k == self.N:
            return _STAGE_TERMINAL
        return _STAGE_INITIAL if k == 0 else _STAGE_PATH

    def _stage_fields(self, k: int) -> dict:
        """acados field names per stage, constraint rows stacked as [bu; bx; g; h]."""
        ocp, dims, c, cost = self.__ocp, self.__ocp.dims, self.__ocp.constraints, self.__ocp.cost
        t = self._stage_type(k)
        if t == _STAGE_TERMINAL:
            return dict(nu=0, idxbu=np.zeros(0), lbu=np.zeros(0), ubu=np.zeros(0),
                        idxbx=c.idxbx_e, lbx=c.lbx_e, ubx=c.ubx_e,
                        ng=dims.ng_e, C=c.C_e, D=np.zeros((dims.ng_e, 0)), lg=c.lg_e, ug=c.ug_e,
                        nh=dims.nh_e, lh=c.lh_e, uh=c.uh_e,
                        cost_type=cost.cost_type_e, W=cost.W_e, yref=cost.yref_e,
                        Vx=cost.Vx_e, Vu=np.zeros((cost.W_e.shape[0], 0)))
        sfx = '_0' if t == _STAGE_INITIAL else ''
        return dict(nu=dims.nu, idxbu=c.idxbu, lbu=c.lbu, ubu=c.ubu,
                    idxbx=getattr(c, 'idxbx' + sfx), lbx=getattr(c, 'lbx' + sfx), ubx=getattr(c, 'ubx' + sfx),
                    ng=dims.ng, C=c.C, D=c.D, lg=c.lg, ug=c.ug,
                    nh=getattr(dims, 'nh' + sfx), lh=getattr(c, 'lh' + sfx), uh=getattr(c, 'uh' + sfx),
                    cost_type=getattr(cost, 'cost_type' + sfx), W=getattr(cost, 'W' + sfx),
                    yref=getattr(cost, 'yref' + sfx),
                    Vx=getattr(cost, 'Vx' + sfx), Vu=getattr(cost, 'Vu' + sfx))

    def _setup_stage_layout(self):
        self._stages = []
        for k in range(self.N + 1):
            f = self._stage_fields(k)
            nbu, nbx = len(f['idxbu']), len(f['idxbx'])
            ng, nh = f['ng'], f['nh']
            lb = _to_inf(np.concatenate([f['lbu'], f['lbx'], f['lg'], f['lh']]))
            ub = _to_inf(np.concatenate([f['ubu'], f['ubx'], f['ug'], f['uh']]))
            is_eq = np.logical_and(lb == ub, np.isfinite(lb)).astype(np.int32)
            offs = np.cumsum([0, nbu, nbx, ng, nh])
            self._stages.append(dict(fields=f, nbu=nbu, nbx=nbx, ng=ng, nh=nh, lb=lb, ub=ub,
                                     is_eq=is_eq, offs=dict(bu=offs[0], bx=offs[1], g=offs[2], h=offs[3], end=offs[4]),
                                     ny=f['W'].shape[0]))

    # ------------------------------------------------------------------ code generation
    def _codegen_ocp(self) -> AcadosOcp:
        """Copy of the OCP that acados generates the functions for: ERK is reformulated as discrete
        dynamics, so the same generated functions serve both integrator types."""
        gen = copy.deepcopy(self.__ocp)
        opts = gen.solver_options
        if opts.integrator_type == 'ERK':
            gen.model.reformulate_with_discrete_dynamics(opts.time_steps[0], int(opts.sim_method_num_steps[0]),
                                                         int(opts.sim_method_num_stages[0]))
            opts.integrator_type = 'DISCRETE'
        gen.code_gen_options.json_file = os.path.join(self.fatrop_dir, 'acados_ocp.json')
        return gen

    def _generate_code(self, gen: AcadosOcp):
        gen.generate_external_functions()
        os.makedirs(self.fatrop_dir, exist_ok=True)
        gen.dump_to_json()
        json_path = gen.code_gen_options.json_file
        render_template('fatrop/acados_fatrop_solver.in.cpp', f'acados_fatrop_solver_{gen.name}.cpp',
                        self.fatrop_dir, json_path)
        render_template('fatrop/CMakeLists.in.txt', 'CMakeLists.txt', self.fatrop_dir, json_path)
        shutil.copy(os.path.join(_TEMPLATE_DIR, 'acados_fatrop_nlp.hpp'), self.fatrop_dir)

    def _build(self, fatrop_dir: Optional[str]):
        """CMake build; the number of parallel jobs follows CMAKE_BUILD_PARALLEL_LEVEL."""
        build_dir = os.path.join(self.fatrop_dir, 'build')
        fatrop_dir = fatrop_dir or os.environ.get('FATROP_DIR')
        cfg = ['cmake', '-S', self.fatrop_dir, '-B', build_dir, '-DCMAKE_BUILD_TYPE=Release']
        if fatrop_dir:
            cfg.append(f'-Dfatrop_DIR={fatrop_dir}')
        for cmd in (cfg, ['cmake', '--build', build_dir, '--config', 'Release']):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f'AcadosFatropOcpSolver: build failed:\n{res.stdout}\n{res.stderr}')

    # ------------------------------------------------------------------ C interface
    def _load_library(self):
        lib_name = f'{get_shared_lib_prefix()}acados_fatrop_{self.__ocp.name}{get_shared_lib_ext()}'
        lib = get_shared_lib(os.path.join(self.fatrop_dir, lib_name))
        prefix = f'{self.__ocp.name}_acados_fatrop_'
        fn = lambda name: getattr(lib, prefix + name)
        vp, ip, dp, cp = ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.c_char_p
        fn('create').argtypes = [ctypes.c_int, ctypes.c_int]
        fn('create').restype = vp
        fn('free').argtypes = [vp]
        fn('setup_stage').argtypes = [vp] + [ctypes.c_int] * 8 + [ip, ctypes.c_int, ip, ctypes.c_int, ctypes.c_int, ip]
        fn('set').argtypes = [vp, ctypes.c_int, cp, dp, ctypes.c_int]
        fn('build').argtypes = [vp]
        fn('set_option_int').argtypes = [vp, cp, ctypes.c_int]
        fn('set_option_double').argtypes = [vp, cp, ctypes.c_double]
        fn('set_option_bool').argtypes = [vp, cp, ctypes.c_int]
        fn('solve').argtypes = [vp]
        fn('get').argtypes = [vp, ctypes.c_int, cp, dp]
        fn('get_stat').argtypes = [vp, cp]
        fn('get_stat').restype = ctypes.c_double
        self._lib = lib
        self._fn = fn
        self._handle = fn('create')(self.N, int(self.exact_hessian))

    def __del__(self):
        if getattr(self, '_handle', None):
            self._fn('free')(self._handle)
            self._handle = None

    def _c_set(self, k: int, field: str, value):
        v = np.ascontiguousarray(np.asarray(value, dtype=np.float64).ravel(order='F'))
        if self._fn('set')(self._handle, k, field.encode(), v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v.size):
            raise ValueError(f'AcadosFatropOcpSolver: setting {field} at stage {k} failed.')

    def _setup_solver_data(self):
        ocp, dims = self.__ocp, self.__ocp.dims
        opts = ocp.solver_options
        x_init = ocp.constraints.x0 if ocp.constraints.has_x0 else np.zeros(dims.nx)
        t = 0.
        for k, st in enumerate(self._stages):
            f = st['fields']
            ip = ctypes.POINTER(ctypes.c_int)
            idxbu = np.ascontiguousarray(f['idxbu'], dtype=np.int32)
            idxbx = np.ascontiguousarray(f['idxbx'], dtype=np.int32)
            is_eq = np.ascontiguousarray(st['is_eq'], dtype=np.int32)
            self._fn('setup_stage')(
                self._handle, k, self._stage_type(k), dims.nx, f['nu'], dims.np,
                _COST_TYPES[f['cost_type']], st['ny'],
                st['nbu'], idxbu.ctypes.data_as(ip), st['nbx'], idxbx.ctypes.data_as(ip),
                st['ng'], st['nh'], is_eq.ctypes.data_as(ip))
            self._c_set(k, 'lb', st['lb'])
            self._c_set(k, 'ub', st['ub'])
            if st['ng'] > 0:
                self._c_set(k, 'C', f['C'])
                if f['nu'] > 0:
                    self._c_set(k, 'D', f['D'])
            if st['ny'] > 0:
                self._c_set(k, 'W', f['W'])
                self._c_set(k, 'yref', f['yref'])
                if f['cost_type'] == 'LINEAR_LS':
                    self._c_set(k, 'Vx', f['Vx'])
                    if f['nu'] > 0:
                        self._c_set(k, 'Vu', f['Vu'])
            if dims.np > 0:
                self._c_set(k, 'p', ocp.parameter_values)
            self._c_set(k, 'cost_scaling', [opts.cost_scaling[k]])
            self._c_set(k, 't', [t])
            if k < self.N:
                t += opts.time_steps[k]
            self._c_set(k, 'x', x_init)
            if f['nu'] > 0:
                self._c_set(k, 'u', np.zeros(f['nu']))

    # ------------------------------------------------------------------ public API
    def options_set(self, name: str, value):
        if isinstance(value, bool):
            ret = self._fn('set_option_bool')(self._handle, name.encode(), int(value))
        elif isinstance(value, (int, np.integer)):
            ret = self._fn('set_option_int')(self._handle, name.encode(), int(value))
        else:
            ret = self._fn('set_option_double')(self._handle, name.encode(), float(value))
        if ret:
            raise ValueError(f'AcadosFatropOcpSolver: could not set fatrop option {name}.')

    def set(self, stage: int, field: str, value):
        """Fields: x, u (initial guess), p, yref, W, lbx, ubx, lbu, ubu, lg, ug, lh, uh."""
        st = self._stages[stage]
        blocks = {'lbu': ('bu', 'lb'), 'ubu': ('bu', 'ub'), 'lbx': ('bx', 'lb'), 'ubx': ('bx', 'ub'),
                  'lg': ('g', 'lb'), 'ug': ('g', 'ub'), 'lh': ('h', 'lb'), 'uh': ('h', 'ub')}
        if field in blocks:
            blk, side = blocks[field]
            o = st['offs']
            start = o[blk]
            end = list(o.values())[list(o.keys()).index(blk) + 1]
            value = _to_inf(np.asarray(value).ravel())
            if value.size != end - start:
                raise ValueError(f'AcadosFatropOcpSolver: {field} at stage {stage} has size {end - start}, got {value.size}.')
            st[side][start:end] = value
            # equality rows must stay equalities; checked on solve()
            self._c_set(stage, side, st[side])
        elif field in ('x', 'u', 'p', 'yref', 'W'):
            self._c_set(stage, field, value)
        else:
            raise ValueError(f'AcadosFatropOcpSolver.set: unsupported field {field}.')

    def constraints_set(self, stage: int, field: str, value):
        self.set(stage, field, value)

    def cost_set(self, stage: int, field: str, value):
        self.set(stage, field, value)

    def _check_equalities(self):
        for k, st in enumerate(self._stages):
            if np.any(st['is_eq'].astype(bool) & (st['lb'] != st['ub'])):
                raise ValueError(f'AcadosFatropOcpSolver: an equality row at stage {k} got lb != ub; '
                                 'the eq/ineq structure is fixed at creation, recreate the solver.')

    def solve(self) -> int:
        """Solve the OCP; returns fatrop's return flag (0 = success, 2 = acceptable)."""
        self._check_equalities()
        self._status = int(self._fn('solve')(self._handle))
        return self._status

    def solve_for_x0(self, x0_bar: np.ndarray) -> np.ndarray:
        self.set(0, 'lbx', x0_bar)
        self.set(0, 'ubx', x0_bar)
        self.solve()
        return self.get(0, 'u')

    @property
    def status(self) -> int:
        return self._status

    def get(self, stage: int, field: str) -> np.ndarray:
        if field == 'x':
            n = self.__ocp.dims.nx
        elif field == 'u':
            n = self._stages[stage]['fields']['nu']
        elif field == 'pi':
            n = self.__ocp.dims.nx
        else:
            raise ValueError(f'AcadosFatropOcpSolver.get: unsupported field {field}.')
        out = np.zeros(n)
        if n > 0 and self._fn('get')(self._handle, stage, field.encode(),
                                                 out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))):
            raise ValueError(f'AcadosFatropOcpSolver.get: {field} not available at stage {stage}.')
        return out

    def get_stats(self, field: str):
        """Fields: nlp_iter (alias sqp_iter), time_tot, status."""
        v = self._fn('get_stat')(self._handle, field.encode())
        return int(v) if field in ('nlp_iter', 'sqp_iter', 'status') else v
