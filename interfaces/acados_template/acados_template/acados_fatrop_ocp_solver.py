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

_COST_TYPES = {'LINEAR_LS': 1, 'NONLINEAR_LS': 2, 'EXTERNAL': 3}
_BOUNDS = ('lbu', 'ubu', 'lbx', 'ubx', 'lg', 'ug', 'lh', 'uh')

_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c_templates_tera', 'fatrop')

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
                 fatrop_options: Optional[dict] = None, build: bool = True):
        if not isinstance(ocp, AcadosOcp):
            raise TypeError('ocp should be of type AcadosOcp.')
        self.__ocp = ocp
        ocp.make_consistent()
        self._check_supported()

        self.N = ocp.solver_options.N_horizon
        self.exact_hessian = ocp.solver_options.hessian_approx == 'EXACT'
        self.code_export_dir = os.path.abspath(ocp.code_gen_options.code_export_directory)
        self.fatrop_dir = os.path.join(self.code_export_dir, 'fatrop')

        gen = self._codegen_ocp()
        if not build and not AcadosOcpSolver.is_code_reuse_possible(gen, False, 0.):
            print('AcadosFatropOcpSolver: code reuse not possible, generating and building.')
            build = True
        if build:
            self._generate_code(gen)
            self._build(fatrop_dir)

        self._load_library()
        self._setup_solver_data()
        if self._fn('build')(self._handle):
            raise RuntimeError('AcadosFatropOcpSolver: building the fatrop solver failed.')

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
    def _stage_fields(self, k: int) -> dict:
        """acados data of node k, constraint rows stacked as [bu; bx; g; h]."""
        dims, c, cost = self.__ocp.dims, self.__ocp.constraints, self.__ocp.cost
        if k == self.N:
            return dict(nu=0, idxbu=[], lbu=[], ubu=[], idxbx=c.idxbx_e, lbx=c.lbx_e, ubx=c.ubx_e,
                        ng=dims.ng_e, C=c.C_e, D=[], lg=c.lg_e, ug=c.ug_e, nh=dims.nh_e, lh=c.lh_e, uh=c.uh_e,
                        cost_type=cost.cost_type_e, W=cost.W_e, yref=cost.yref_e, Vx=cost.Vx_e, Vu=[])
        sfx = '_0' if k == 0 else ''
        return dict(nu=dims.nu, idxbu=c.idxbu, lbu=c.lbu, ubu=c.ubu,
                    idxbx=getattr(c, 'idxbx' + sfx), lbx=getattr(c, 'lbx' + sfx), ubx=getattr(c, 'ubx' + sfx),
                    ng=dims.ng, C=c.C, D=c.D, lg=c.lg, ug=c.ug,
                    nh=getattr(dims, 'nh' + sfx), lh=getattr(c, 'lh' + sfx), uh=getattr(c, 'uh' + sfx),
                    cost_type=getattr(cost, 'cost_type' + sfx), W=getattr(cost, 'W' + sfx),
                    yref=getattr(cost, 'yref' + sfx), Vx=getattr(cost, 'Vx' + sfx), Vu=getattr(cost, 'Vu' + sfx))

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
        vp, ip, dp, cp, i = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
                             ctypes.c_char_p, ctypes.c_int)
        fn('create').argtypes = [i, i, i, i]
        fn('create').restype = vp
        fn('free').argtypes = [vp]
        fn('setup_stage').argtypes = [vp, i, i, i, i, i, ip, i, ip, i, i]
        fn('set').argtypes = [vp, i, cp, dp, i]
        fn('build').argtypes = [vp]
        fn('option_set').argtypes = [vp, cp, i, ctypes.c_double]
        fn('solve').argtypes = [vp]
        fn('get').argtypes = [vp, i, cp, dp]
        fn('get_stat').argtypes = [vp, cp, dp]
        self._fn = fn
        dims = self.__ocp.dims
        self._handle = fn('create')(self.N, dims.nx, dims.np, int(self.exact_hessian))
        if not self._handle:
            raise RuntimeError('AcadosFatropOcpSolver: creating the solver failed.')

    def __del__(self):
        if getattr(self, '_handle', None):
            self._fn('free')(self._handle)
            self._handle = None

    def _c_set(self, k: int, field: str, value):
        v = np.ascontiguousarray(np.asarray(value, dtype=np.float64).ravel(order='F'))
        if self._fn('set')(self._handle, k, field.encode(), v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v.size):
            raise ValueError(f'AcadosFatropOcpSolver: setting {field} at stage {k} failed.')

    def _setup_solver_data(self):
        ocp = self.__ocp
        opts = ocp.solver_options
        x_init = ocp.constraints.x0 if ocp.constraints.has_x0 else np.zeros(ocp.dims.nx)
        ip = ctypes.POINTER(ctypes.c_int)
        for k in range(self.N + 1):
            f = self._stage_fields(k)
            idxbu = np.ascontiguousarray(f['idxbu'], dtype=np.int32)
            idxbx = np.ascontiguousarray(f['idxbx'], dtype=np.int32)
            ny = np.shape(f['W'])[0]
            if self._fn('setup_stage')(self._handle, k, f['nu'], _COST_TYPES[f['cost_type']], ny,
                                       idxbu.size, idxbu.ctypes.data_as(ip), idxbx.size, idxbx.ctypes.data_as(ip),
                                       f['ng'], f['nh']):
                raise RuntimeError(f'AcadosFatropOcpSolver: setting up stage {k} failed.')
            data = dict(lbu=f['lbu'], ubu=f['ubu'], lbx=f['lbx'], ubx=f['ubx'], lg=f['lg'], ug=f['ug'],
                        lh=f['lh'], uh=f['uh'], C=f['C'], D=f['D'], W=f['W'], yref=f['yref'], p=ocp.parameter_values,
                        cost_scaling=[opts.cost_scaling[k]], t=[sum(opts.time_steps[:k])], x=x_init)
            if f['cost_type'] == 'LINEAR_LS':
                data.update(Vx=f['Vx'], Vu=f['Vu'])
            for field, value in data.items():
                if np.size(value) > 0:
                    self._c_set(k, field, _to_inf(value) if field in _BOUNDS else value)

    # ------------------------------------------------------------------ public API
    def options_set(self, name: str, value):
        """Set a fatrop option (fatrop's option names)."""
        kind = 2 if isinstance(value, bool) else 0 if isinstance(value, (int, np.integer)) else 1
        if self._fn('option_set')(self._handle, name.encode(), kind, float(value)):
            raise ValueError(f'AcadosFatropOcpSolver: could not set fatrop option {name}.')

    def _check_stage(self, stage: int):
        if not isinstance(stage, (int, np.integer)) or not 0 <= stage <= self.N:
            raise IndexError(f'AcadosFatropOcpSolver: stage must be an integer in [0, {self.N}], got {stage}.')

    def set(self, stage: int, field: str, value):
        """Set the initial guess ('x', 'u') or the parameters 'p' of a stage."""
        self._check_stage(stage)
        if field not in ('x', 'u', 'p'):
            raise NotImplementedError(f'AcadosFatropOcpSolver.set: field {field} not supported, use x, u or p.')
        self._c_set(stage, field, value)

    def cost_set(self, stage: int, field: str, value):
        """Set 'yref' or 'W' of a stage."""
        self._check_stage(stage)
        if field not in ('yref', 'W'):
            raise NotImplementedError(f'AcadosFatropOcpSolver.cost_set: field {field} not supported, use yref or W.')
        self._c_set(stage, field, value)

    def constraints_set(self, stage: int, field: str, value):
        """Set a bound ('lbx', 'ubx', 'lbu', 'ubu', 'lg', 'ug', 'lh', 'uh') of a stage.

        Rows with lb == ub when the solver was created are equality constraints, all others
        inequalities. This structure is fixed: solve() raises if it changed.
        """
        self._check_stage(stage)
        if field not in _BOUNDS:
            raise NotImplementedError(f'AcadosFatropOcpSolver.constraints_set: field {field} not supported.')
        self._c_set(stage, field, _to_inf(value))

    def solve(self) -> int:
        """Solve the OCP; returns fatrop's return flag (0 = success, 2 = acceptable)."""
        self._status = int(self._fn('solve')(self._handle))
        if self._status == -2:
            raise ValueError('AcadosFatropOcpSolver: the equality / inequality structure of the constraints changed. '
                             'Rows with lb == ub at creation must stay equalities, all other rows must keep lb < ub.')
        return self._status

    def solve_for_x0(self, x0_bar: np.ndarray) -> np.ndarray:
        self.constraints_set(0, 'lbx', x0_bar)
        self.constraints_set(0, 'ubx', x0_bar)
        self.solve()
        return self.get(0, 'u')

    @property
    def status(self) -> int:
        return self._status

    def get(self, stage: int, field: str) -> np.ndarray:
        """Get 'x', 'u' or 'pi' (stage < N) of the last iterate."""
        self._check_stage(stage)
        sizes = dict(x=self.__ocp.dims.nx, u=self._stage_fields(stage)['nu'])
        if stage < self.N:
            sizes['pi'] = self.__ocp.dims.nx
        if field not in sizes:
            raise NotImplementedError(f'AcadosFatropOcpSolver.get: field {field} not available at stage {stage}.')
        out = np.zeros(sizes[field])
        if self._fn('get')(self._handle, stage, field.encode(), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))):
            raise RuntimeError(f'AcadosFatropOcpSolver.get: getting {field} at stage {stage} failed.')
        return out

    def get_stats(self, field: str):
        """Fields: nlp_iter, time_tot, status."""
        if field not in ('nlp_iter', 'time_tot', 'status'):
            raise NotImplementedError(f'AcadosFatropOcpSolver.get_stats: field {field} not supported.')
        out = ctypes.c_double()
        self._fn('get_stat')(self._handle, field.encode(), ctypes.byref(out))
        return int(out.value) if field != 'time_tot' else out.value
