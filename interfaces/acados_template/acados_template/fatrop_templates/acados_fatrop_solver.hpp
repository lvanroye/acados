//
// Copyright (c) The acados authors.
//
// This file is part of acados.
//
// Licensed under the 2-Clause BSD License.
//
// C API of the native acados -> fatrop backend. The generated glue file defines
// `acados_fatrop_function_table()` and includes this header once.
//

#ifndef ACADOS_FATROP_SOLVER_HPP_
#define ACADOS_FATROP_SOLVER_HPP_

#include <cstring>
#include <iostream>

#include "acados_fatrop_nlp.hpp"

namespace acados_fatrop
{
const FunctionTable &acados_fatrop_function_table();

struct Solver
{
    std::shared_ptr<AcadosFatropProblem> prob;
    fatrop::OptionRegistry options;
    std::unique_ptr<fatrop::IpAlgBuilder<fatrop::OcpType>> builder;
    std::shared_ptr<fatrop::IpAlgorithm<fatrop::OcpType>> alg;
    std::shared_ptr<fatrop::IpData<fatrop::OcpType>> data;
    int status = -1;
    double time_total = 0.;
};

inline void set_vec(std::vector<double> &dst, const double *v, int n, size_t expected,
                    const char *field)
{
    if ((size_t) n != expected)
        throw std::runtime_error(std::string("acados_fatrop: wrong size for field ") + field +
                                 ": got " + std::to_string(n) + ", expected " +
                                 std::to_string(expected));
    dst.assign(v, v + n);
}
}  // namespace acados_fatrop

extern "C" {
using acados_fatrop::Solver;
using acados_fatrop::Stage;

void *acados_fatrop_create(int N, int exact_hessian)
{
    Solver *s = new Solver();
    s->prob = std::make_shared<acados_fatrop::AcadosFatropProblem>(
        acados_fatrop::acados_fatrop_function_table(), N, exact_hessian != 0);
    return s;
}

void acados_fatrop_free(void *h) { delete static_cast<Solver *>(h); }

/// Structural setup of node k. `is_eq` (length nbu+nbx+ng+nh) marks rows that become
/// fatrop equality constraints (lb == ub); all other rows are inequalities.
int acados_fatrop_setup_stage(void *h, int k, int type, int nx, int nu, int np, int cost_type,
                              int ny, int nbu, const int *idxbu, int nbx, const int *idxbx, int ng,
                              int nh, const int *is_eq)
{
    Stage &st = static_cast<Solver *>(h)->prob->stage(k);
    st.type = type;
    st.nx = nx;
    st.nu = nu;
    st.np = np;
    st.cost_type = cost_type;
    st.ny = ny;
    st.nbu = nbu;
    st.nbx = nbx;
    st.ng = ng;
    st.nh = nh;
    st.idxbu.assign(idxbu, idxbu + nbu);
    st.idxbx.assign(idxbx, idxbx + nbx);
    const int ni = st.ni();
    st.target.resize(ni);
    st.neq = st.nineq = 0;
    for (int r = 0; r < ni; ++r) st.target[r] = is_eq[r] ? st.neq++ : -(++st.nineq);
    st.lb.assign(ni, -std::numeric_limits<double>::infinity());
    st.ub.assign(ni, std::numeric_limits<double>::infinity());
    st.W.assign(ny * ny, 0.);
    st.yref.assign(ny, 0.);
    st.Vx.assign(ny * nx, 0.);
    st.Vu.assign(ny * nu, 0.);
    st.C.assign(ng * nx, 0.);
    st.D.assign(ng * nu, 0.);
    return 0;
}

/// Numeric data of node k. Matrices are column-major. Fields:
/// p, W, yref, Vx, Vu, C, D, lb, ub (stacked [bu; bx; g; h]), x, u (initial guess),
/// cost_scaling, t.
int acados_fatrop_set(void *h, int k, const char *field, const double *v, int n)
{
    try
    {
        Stage &s = static_cast<Solver *>(h)->prob->stage(k);
        using acados_fatrop::set_vec;
        if (!strcmp(field, "p"))
            set_vec(s.p, v, n, s.np, field);
        else if (!strcmp(field, "W"))
            set_vec(s.W, v, n, s.ny * s.ny, field);
        else if (!strcmp(field, "yref"))
            set_vec(s.yref, v, n, s.ny, field);
        else if (!strcmp(field, "Vx"))
            set_vec(s.Vx, v, n, s.ny * s.nx, field);
        else if (!strcmp(field, "Vu"))
            set_vec(s.Vu, v, n, s.ny * s.nu, field);
        else if (!strcmp(field, "C"))
            set_vec(s.C, v, n, s.ng * s.nx, field);
        else if (!strcmp(field, "D"))
            set_vec(s.D, v, n, s.ng * s.nu, field);
        else if (!strcmp(field, "lb"))
            set_vec(s.lb, v, n, s.ni(), field);
        else if (!strcmp(field, "ub"))
            set_vec(s.ub, v, n, s.ni(), field);
        else if (!strcmp(field, "x"))
            set_vec(s.x_init, v, n, s.nx, field);
        else if (!strcmp(field, "u"))
            set_vec(s.u_init, v, n, s.nu, field);
        else if (!strcmp(field, "cost_scaling") && n == 1)
            s.cost_scaling = v[0];
        else if (!strcmp(field, "t") && n == 1)
            s.t = v[0];
        else
            throw std::runtime_error(std::string("acados_fatrop: unknown field ") + field);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}

/// Build the fatrop algorithm (once). Later solves reuse it.
int acados_fatrop_build(void *h)
{
    Solver *s = static_cast<Solver *>(h);
    s->prob->finalize();
    auto nlp = std::make_shared<fatrop::NlpOcpTpl<fatrop::AcadosOcpTag>>(s->prob);
    s->builder.reset(new fatrop::IpAlgBuilder<fatrop::OcpType>(nlp));
    s->alg = s->builder->with_options_registry(&s->options).build();
    s->data = s->builder->get_ipdata();
    return 0;
}

int acados_fatrop_set_option_int(void *h, const char *name, int v)
{
    try
    {
        static_cast<Solver *>(h)->options.set_option(name, fatrop::Index(v));
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
int acados_fatrop_set_option_double(void *h, const char *name, double v)
{
    try
    {
        static_cast<Solver *>(h)->options.set_option(name, fatrop::Scalar(v));
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
int acados_fatrop_set_option_bool(void *h, const char *name, int v)
{
    try
    {
        static_cast<Solver *>(h)->options.set_option(name, bool(v));
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}

/// Solve; the solution becomes the initial guess of the next solve (acados semantics).
int acados_fatrop_solve(void *h)
{
    Solver *s = static_cast<Solver *>(h);
    fatrop::IpSolverReturnFlag ret;
    try
    {
        ret = s->alg->optimize();
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return -1;
    }
    s->status = static_cast<int>(ret);
    s->time_total = s->data->timing_statistics().full_algorithm.elapsed();
    const auto &info = s->data->info();
    const double *xp = s->data->current_iterate().primal_x().data();
    for (int k = 0; k <= s->prob->N(); ++k)
    {
        Stage &st = s->prob->stage(k);
        std::memcpy(st.u_init.data(), xp + info.offsets_primal_u[k], st.nu * sizeof(double));
        std::memcpy(st.x_init.data(), xp + info.offsets_primal_x[k], st.nx * sizeof(double));
    }
    return s->status;
}

/// Fields: x, u, pi (dynamics multipliers, fatrop sign convention L = f + pi^T (phi - x+)).
int acados_fatrop_get(void *h, int k, const char *field, double *out)
{
    Solver *s = static_cast<Solver *>(h);
    const Stage &st = s->prob->stage(k);
    if (!strcmp(field, "x"))
        std::memcpy(out, st.x_init.data(), st.nx * sizeof(double));
    else if (!strcmp(field, "u"))
        std::memcpy(out, st.u_init.data(), st.nu * sizeof(double));
    else if (!strcmp(field, "pi") && k < s->prob->N())
    {
        const auto &info = s->data->info();
        const double *lp = s->data->current_iterate().dual_eq().data();
        std::memcpy(out, lp + info.offsets_g_eq_dyn[k], st.nx_next * sizeof(double));
    }
    else
        return 1;
    return 0;
}

/// Residuals of node k at the current initial guess (for testing): dynamics b_k (k < N),
/// equality residuals and inequality values.
int acados_fatrop_eval_residuals(void *h, int k, double *b, double *geq, double *gineq)
{
    Solver *s = static_cast<Solver *>(h);
    Stage &st = s->prob->stage(k);
    try
    {
        s->prob->eval_g(k, st.u_init.data(), st.x_init.data(), geq, gineq);
        if (k < s->prob->N())
            s->prob->eval_b(k, s->prob->stage(k + 1).x_init.data(), st.u_init.data(),
                            st.x_init.data(), b);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}

/// Stats: "sqp_iter"/"nlp_iter" (iterations), "time_tot" [s], "status".
double acados_fatrop_get_stat(void *h, const char *field)
{
    Solver *s = static_cast<Solver *>(h);
    if (!strcmp(field, "nlp_iter") || !strcmp(field, "sqp_iter"))
        return s->data->iteration_number();
    if (!strcmp(field, "time_tot")) return s->time_total;
    if (!strcmp(field, "status")) return s->status;
    return std::nan("");
}
} /* extern "C" */

#endif  // ACADOS_FATROP_SOLVER_HPP_
