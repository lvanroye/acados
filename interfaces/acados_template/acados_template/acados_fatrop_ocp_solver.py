#
# Copyright (c) The acados authors.
#
# This file is part of acados.
#
# Licensed under the 2-Clause BSD License.
#
"""
Native fatrop solver for acados OCPs.

Unlike `AcadosCasadiOcpSolver(ocp, solver="fatrop")`, which unrolls the horizon into one CasADi
NLP, this solver evaluates acados' generated functions (one set per stage type: initial, path,
terminal) on every node from C++ (c_templates_tera/fatrop/acados_fatrop_nlp.hpp). Generated code
size does not depend on the horizon length.
"""

import ctypes
import copy
import os
import shutil
import subprocess
from typing import Optional

import casadi as ca
import numpy as np

from .acados_ocp import AcadosOcp
from .acados_ocp_solver import AcadosOcpSolver
from .utils import (ACADOS_INFTY, fatrop_return_flag_to_status, get_shared_lib, get_shared_lib_ext,
                    get_shared_lib_prefix, is_empty, render_template)

_COST_TYPES = {'LINEAR_LS': 1, 'NONLINEAR_LS': 2, 'EXTERNAL': 3}
_BOUNDS = ('lbu', 'ubu', 'lbx', 'ubx', 'lg', 'ug', 'lh', 'uh')

_TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'c_templates_tera', 'fatrop')
# acados option -> fatrop option
_OPTIONS = {'nlp_solver_max_iter': 'max_iter', 'nlp_solver_tol_stat': 'tolerance',
            'nlp_solver_tol_eq': 'constr_viol_tol', 'nlp_solver_tol_ineq': 'constr_viol_tol',
            'nlp_solver_tol_comp': 'compl_inf_tol', 'print_level': 'print_level'}
_STATS = ('nlp_iter', 'time_tot', 'status', 'fatrop_status')


def _to_inf(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).copy()
    v[v >= ACADOS_INFTY] = np.inf
    v[v <= -ACADOS_INFTY] = -np.inf
    return v


class AcadosFatropOcpSolver:
    """
    Solve an `AcadosOcp` with fatrop, evaluating acados-generated functions stage-wise.

    Supported:
      - dynamics: DISCRETE, ERK with 4 stages (uniform time steps and number of steps)
      - cost: LINEAR_LS, NONLINEAR_LS, EXTERNAL
      - constraints: bounds on x and u, linear (C, D), nonlinear h; rows with lb == ub become
        equality constraints (e.g. the initial state), rows without finite bound are dropped
      - hessian_approx: EXACT, GAUSS_NEWTON

    Not supported: slacks, algebraic variables z, p_global, BGP / CONVEX_OVER_NONLINEAR,
    IRK / GNSF, cost_discretization INTEGRATOR, ext_cost_num_hess.
    Ignored (fatrop uses its own algorithm): nlp_solver_type, the QP, globalization and
    regularization options of the acados C solver.

    Options: nlp_solver_max_iter -> max_iter - 1 (fatrop stops after max_iter + 1 iterations, so at
    most nlp_solver_max_iter iterations are done), nlp_solver_tol_stat -> tolerance (fatrop's overall
    scaled NLP error), min(nlp_solver_tol_eq, nlp_solver_tol_ineq) -> constr_viol_tol,
    nlp_solver_tol_comp -> compl_inf_tol, print_level > 0 -> fatrop's iteration output.

    Status: fatrop's return flag is mapped by :py:func:`acados_template.utils.fatrop_return_flag_to_status`;
    the raw flag is available as get_stats('fatrop_status').

    :param ocp: the OCP
    :param fatrop_dir: directory containing fatropConfig.cmake (default: env FATROP_DIR, else
        CMake's default search path)
    :param fatrop_options: dict of fatrop options, applied after the acados options
    :param build: generate and compile code; if False, the previous build is reused if it was
        generated from the same OCP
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
        # generated solver code, next to acados' generated functions
        self._code_dir = os.path.join(os.path.abspath(ocp.code_gen_options.code_export_directory), 'fatrop')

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

        opts = ocp.solver_options
        for name in ('nlp_solver_max_iter', 'nlp_solver_tol_stat', 'nlp_solver_tol_comp', 'print_level'):
            self.options_set(name, getattr(opts, name))
        self.options_set('nlp_solver_tol_eq', min(opts.nlp_solver_tol_eq, opts.nlp_solver_tol_ineq))
        for name, value in (fatrop_options or {}).items():
            self.options_set(name, value)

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
        if opts.integrator_type == 'ERK':
            if not (np.allclose(opts.time_steps, opts.time_steps[0]) and
                    np.all(opts.sim_method_num_steps == opts.sim_method_num_steps[0]) and
                    np.all(opts.sim_method_num_stages == opts.sim_method_num_stages[0])):
                raise NotImplementedError('AcadosFatropOcpSolver: ERK requires uniform time steps, '
                                          'sim_method_num_steps and sim_method_num_stages.')
            if opts.sim_method_num_stages[0] != 4:
                # the dynamics are discretized with casadi.simpleRK, which only implements RK4
                raise NotImplementedError('AcadosFatropOcpSolver: ERK requires sim_method_num_stages = 4.')
            if not is_empty(model.t) and ca.depends_on(model.f_expl_expr, model.t):
                raise NotImplementedError('AcadosFatropOcpSolver: ERK dynamics depending on model.t are not supported.')
        if opts.N_horizon == 0:
            raise NotImplementedError('AcadosFatropOcpSolver: N_horizon = 0 is not supported.')
        if model.dyn_ext_fun_type != 'casadi':
            raise NotImplementedError('AcadosFatropOcpSolver: only dyn_ext_fun_type casadi is supported.')
        if opts.cost_discretization != 'EULER':
            raise NotImplementedError('AcadosFatropOcpSolver: only cost_discretization EULER is supported.')
        if opts.hessian_approx == 'EXACT' and not (opts.exact_hess_dyn and opts.exact_hess_cost and opts.exact_hess_constr):
            raise NotImplementedError('AcadosFatropOcpSolver: exact_hess_dyn/cost/constr = 0 are not supported.')
        if opts.ext_cost_num_hess:
            raise NotImplementedError('AcadosFatropOcpSolver: ext_cost_num_hess is not supported.')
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
        gen.code_gen_options.json_file = os.path.join(self._code_dir, 'acados_ocp.json')
        return gen

    def _generate_code(self, gen: AcadosOcp):
        gen.generate_external_functions()
        os.makedirs(self._code_dir, exist_ok=True)
        gen.dump_to_json()
        json_path = gen.code_gen_options.json_file
        render_template('fatrop/acados_fatrop_solver.in.cpp', f'acados_fatrop_solver_{gen.name}.cpp',
                        self._code_dir, json_path)
        render_template('fatrop/CMakeLists.in.txt', 'CMakeLists.txt', self._code_dir, json_path)
        shutil.copy(os.path.join(_TEMPLATE_DIR, 'acados_fatrop_nlp.hpp'), self._code_dir)

    def _build(self, fatrop_dir: Optional[str]):
        """CMake build; the number of parallel jobs follows CMAKE_BUILD_PARALLEL_LEVEL."""
        build_dir = os.path.join(self._code_dir, 'build')
        fatrop_dir = fatrop_dir or os.environ.get('FATROP_DIR')
        cfg = ['cmake', '-S', self._code_dir, '-B', build_dir, '-DCMAKE_BUILD_TYPE=Release']
        if fatrop_dir:
            cfg.append(f'-Dfatrop_DIR={fatrop_dir}')
        for cmd in (cfg, ['cmake', '--build', build_dir, '--config', 'Release']):
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f'AcadosFatropOcpSolver: build failed:\n{res.stdout}\n{res.stderr}')

    # ------------------------------------------------------------------ C interface
    def _load_library(self):
        lib_name = f'{get_shared_lib_prefix()}acados_fatrop_{self.__ocp.name}{get_shared_lib_ext()}'
        lib = get_shared_lib(os.path.join(self._code_dir, lib_name))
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
        fn('option_set').argtypes = [vp, cp, ctypes.c_double, cp]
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
            ls = f['cost_type'] != 'EXTERNAL'
            ny = np.shape(f['W'])[0] if ls else 0
            if self._fn('setup_stage')(self._handle, k, f['nu'], _COST_TYPES[f['cost_type']], ny,
                                       idxbu.size, idxbu.ctypes.data_as(ip), idxbx.size, idxbx.ctypes.data_as(ip),
                                       f['ng'], f['nh']):
                raise RuntimeError(f'AcadosFatropOcpSolver: setting up stage {k} failed.')
            data = dict(lbu=f['lbu'], ubu=f['ubu'], lbx=f['lbx'], ubx=f['ubx'], lg=f['lg'], ug=f['ug'],
                        lh=f['lh'], uh=f['uh'], C=f['C'], D=f['D'], p=ocp.parameter_values,
                        cost_scaling=[opts.cost_scaling[k]], t=[sum(opts.time_steps[:k])], x=x_init)
            if ls:
                data.update(W=f['W'], yref=f['yref'])
            if f['cost_type'] == 'LINEAR_LS':
                data.update(Vx=f['Vx'], Vu=f['Vu'])
            for field, value in data.items():
                if np.size(value) > 0:
                    self._c_set(k, field, _to_inf(value) if field in _BOUNDS else value)

    # ------------------------------------------------------------------ public API
    def options_set(self, field: str, value):
        """
        Set an option: the acados options nlp_solver_max_iter, nlp_solver_tol_stat,
        nlp_solver_tol_eq, nlp_solver_tol_ineq, nlp_solver_tol_comp and print_level are mapped to
        fatrop (see class docstring); any other name is passed to fatrop unchanged. Numbers are
        converted to the type of the fatrop option.
        """
        is_str = isinstance(value, str)
        if not is_str and not isinstance(value, (bool, int, float, np.integer, np.floating)):
            raise TypeError(f'AcadosFatropOcpSolver: option {field} must be a number, bool or string, got {value!r}.')
        if field == 'print_level' and not is_str:
            value = 5 if value > 0 else 0
        if field == 'nlp_solver_max_iter' and not is_str:
            value = value - 1
        name = _OPTIONS.get(field, field)
        ret = self._fn('option_set')(self._handle, name.encode(), 0. if is_str else float(value),
                                     value.encode() if is_str else None)
        if ret == 2:
            raise ValueError(f'AcadosFatropOcpSolver: unknown option {field}.')
        if ret == 3:
            raise TypeError(f'AcadosFatropOcpSolver: wrong type for option {field}: {value!r}.')
        if ret:
            raise ValueError(f'AcadosFatropOcpSolver: could not set option {field} to {value!r}.')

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

        Rows with lb == ub when the solver was created are equality constraints, rows without finite
        bound are dropped, all others are inequalities. This structure is fixed: solve() raises if it
        changed.
        """
        self._check_stage(stage)
        if field not in _BOUNDS:
            raise NotImplementedError(f'AcadosFatropOcpSolver.constraints_set: field {field} not supported.')
        value = _to_inf(value)
        if np.any(np.isnan(value)):
            raise ValueError(f'AcadosFatropOcpSolver.constraints_set: {field} at stage {stage} contains NaN.')
        self._c_set(stage, field, value)

    def solve(self) -> int:
        """Solve the OCP; returns the acados status, see the class docstring."""
        flag = int(self._fn('solve')(self._handle))
        self._status = fatrop_return_flag_to_status(flag)
        if flag == -2:
            raise ValueError('AcadosFatropOcpSolver: the equality / inequality structure of the constraints changed. '
                             'Rows with lb == ub at creation must stay equalities, rows without finite bound must stay '
                             'unbounded, all other rows must keep lb < ub.')
        return self._status

    def solve_for_x0(self, x0_bar: np.ndarray, fail_on_nonzero_status: bool = True) -> np.ndarray:
        """Set the initial state, solve and return u0; raises on a nonzero status unless told not to."""
        if not np.all(np.isfinite(x0_bar)):
            raise ValueError('AcadosFatropOcpSolver.solve_for_x0: x0_bar must be finite.')
        self.constraints_set(0, 'lbx', x0_bar)
        self.constraints_set(0, 'ubx', x0_bar)
        status = self.solve()
        if status != 0 and fail_on_nonzero_status:
            raise RuntimeError(f'AcadosFatropOcpSolver.solve_for_x0: solve returned status {status}.')
        return self.get(0, 'u')

    @property
    def status(self) -> int:
        return self._status

    def get(self, stage: int, field: str) -> np.ndarray:
        """
        Get 'x', 'u', 'pi' (stage < N) or 'lam' of the last iterate.

        pi and lam follow the acados conventions; lam is ordered [lbu, lbx, lg, lh, ubu, ubx, ug, uh].
        """
        self._check_stage(stage)
        f = self._stage_fields(stage)
        ni = len(f['idxbu']) + len(f['idxbx']) + f['ng'] + f['nh']
        sizes = dict(x=self.__ocp.dims.nx, u=f['nu'], lam=ni)
        if stage < self.N:
            sizes['pi'] = self.__ocp.dims.nx
        if field not in sizes:
            raise NotImplementedError(f'AcadosFatropOcpSolver.get: field {field} not available at stage {stage}.')
        out = np.zeros(sizes[field])
        if self._fn('get')(self._handle, stage, field.encode(), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))):
            raise RuntimeError(f'AcadosFatropOcpSolver.get: getting {field} at stage {stage} failed.')
        if field == 'lam':
            # one signed multiplier per row, positive if the upper bound is active
            out = np.concatenate([np.maximum(-out, 0.), np.maximum(out, 0.)])
        return out

    def get_cost(self) -> float:
        """Cost of the last iterate (including cost_scaling)."""
        return self._get_stat('cost')

    def print_statistics(self):
        """Print a summary of the last solve."""
        print(f"fatrop: status {self._status} (fatrop flag {self.get_stats('fatrop_status')}), "
              f"{self.get_stats('nlp_iter')} iterations, {1e3 * self.get_stats('time_tot'):.3f} ms, "
              f"cost {self.get_cost():.6e}")

    def _get_stat(self, field: str) -> float:
        out = ctypes.c_double()
        if self._fn('get_stat')(self._handle, field.encode(), ctypes.byref(out)):
            raise RuntimeError(f'AcadosFatropOcpSolver: getting {field} failed.')
        return out.value

    def get_stats(self, field: str):
        """Fields: nlp_iter, time_tot [s], status (acados), fatrop_status (fatrop's return flag)."""
        if field not in _STATS:
            raise NotImplementedError(f'AcadosFatropOcpSolver.get_stats: field {field} not supported, use one of {_STATS}.')
        if field == 'status':
            return self._status
        value = self._get_stat('status' if field == 'fatrop_status' else field)
        return value if field == 'time_tot' else int(value)
