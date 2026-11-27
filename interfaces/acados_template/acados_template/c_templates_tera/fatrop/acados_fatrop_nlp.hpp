//
// Copyright (c) The acados authors.
//
// This file is part of acados.
//
// Licensed under the 2-Clause BSD License.
//
// Native fatrop backend for acados OCPs.
//
// acados generates one set of CasADi functions per *stage type* (initial / path / terminal), e.g.
// `<model>_dyn_disc_phi_fun_jac_hess`, `<model>_cost_y_fun_jac_ut_xt`,
// `<model>_constr_h_fun_jac_uxt_zt_hess`, ... These are evaluated with stage-wise data (p, yref,
// W, bounds) on every node. This file wires exactly those functions into fatrop by specializing
// fatrop::NlpOcpTpl for a new tag (fatrop::AcadosOcpTag): the horizon loops live here and call
// the generated code directly, so no code is duplicated per time step and nothing is unrolled.
//
// Conventions used by both acados' generated functions and fatrop:
//   - variables of a stage are ordered [u; x]
//   - jacobians are returned transposed, (nu+nx) x n_out   (acados "jac_uxt", fatrop "Ggt")
//   - Lagrangian L = f + lam^T c                           (+ sign on every multiplier)
//

#ifndef ACADOS_FATROP_NLP_HPP_
#define ACADOS_FATROP_NLP_HPP_

#include <cmath>
#include <fatrop/fatrop.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fatrop
{
struct AcadosOcpTag
{
};
}  // namespace fatrop

namespace acados_fatrop
{
using fatrop::blasfeo_gese_wrap;
using fatrop::blasfeo_matel_wrap;
using fatrop::Index;
using fatrop::Scalar;

// acados generates CasADi code with casadi_int = int (see AcadosCodeGenOptions).
typedef int casadi_int;

/// Raw symbols of one CasADi-generated C function.
struct CasadiFunctionDef
{
    int (*eval)(const double **arg, double **res, casadi_int *iw, double *w, int mem);
    int (*work)(casadi_int *sz_arg, casadi_int *sz_res, casadi_int *sz_iw, casadi_int *sz_w);
    const casadi_int *(*sparsity_in)(casadi_int i);
    const casadi_int *(*sparsity_out)(casadi_int i);
    casadi_int (*n_in)(void);
    casadi_int (*n_out)(void);
};

/// Owns the work arrays of one generated function; outputs are kept in CasADi's sparse
/// (nonzeros-only) format and scattered where needed, so no densification buffer is built.
class CasadiEval
{
 public:
    explicit CasadiEval(const CasadiFunctionDef &def) : def_(def)
    {
        casadi_int sz_arg, sz_res, sz_iw, sz_w;
        def_.work(&sz_arg, &sz_res, &sz_iw, &sz_w);
        arg_.assign(sz_arg, nullptr);
        res_.assign(sz_res, nullptr);
        iw_.resize(sz_iw);
        w_.resize(sz_w);
        const casadi_int n_out = def_.n_out();
        out_.resize(n_out);
        sp_.resize(n_out);
        for (casadi_int i = 0; i < n_out; ++i)
        {
            // CasADi's compressed pattern: {nrow, ncol, 1} if dense, full CCS otherwise
            const casadi_int *sp = def_.sparsity_out(i);
            Pattern &pt = sp_[i];
            pt.nrow = sp[0];
            pt.ncol = sp[1];
            pt.dense = (pt.ncol > 0 && sp[2] == 1) || (pt.ncol == 0 && pt.nrow == 0);
            if (!pt.dense)
            {
                pt.colind = sp + 2;
                pt.row = sp + 3 + pt.ncol;
            }
            out_[i].resize(pt.dense ? pt.nrow * pt.ncol : sp[2 + pt.ncol]);
        }
    }
    void set_in(int i, const double *v) { arg_[i] = v; }
    void call()
    {
        for (size_t i = 0; i < out_.size(); ++i) res_[i] = out_[i].data();
        if (def_.eval(arg_.data(), res_.data(), iw_.data(), w_.data(), 0))
            throw std::runtime_error("acados_fatrop: CasADi function evaluation failed");
    }
    /// f(row, col, value) for every structural nonzero of output i.
    template <typename F>
    void for_each_nz(int i, F &&f) const
    {
        const Pattern &pt = sp_[i];
        const double *nz = out_[i].data();
        if (pt.dense)
        {
            for (casadi_int c = 0; c < pt.ncol; ++c)
                for (casadi_int r = 0; r < pt.nrow; ++r) f(r, c, nz[r + pt.nrow * c]);
            return;
        }
        for (casadi_int c = 0; c < pt.ncol; ++c)
            for (casadi_int el = pt.colind[c]; el < pt.colind[c + 1]; ++el)
                f(pt.row[el], c, nz[el]);
    }
    /// Dense column-major copy of output i (dst must hold nrow*ncol entries).
    void dense(int i, double *dst) const
    {
        const casadi_int nrow = sp_[i].nrow;
        for (casadi_int j = 0; j < nrow * sp_[i].ncol; ++j) dst[j] = 0.;
        for_each_nz(i, [&](casadi_int r, casadi_int c, double v) { dst[r + nrow * c] = v; });
    }
    /// M[ai + r, aj + c] += alpha * out_i[r, c]; with `tril` the lower-triangular output is
    /// mirrored to the upper triangle.
    void add_to(int i, MAT *M, int ai, int aj, double alpha, bool tril) const
    {
        for_each_nz(i,
                    [&](casadi_int r, casadi_int c, double v)
                    {
                        blasfeo_matel_wrap(M, ai + r, aj + c) += alpha * v;
                        if (tril && r != c) blasfeo_matel_wrap(M, ai + c, aj + r) += alpha * v;
                    });
    }

 private:
    struct Pattern
    {
        casadi_int nrow = 0, ncol = 0;
        bool dense = true;
        const casadi_int *colind = nullptr, *row = nullptr;
    };
    CasadiFunctionDef def_;
    std::vector<Pattern> sp_;
    std::vector<const double *> arg_;
    std::vector<double *> res_;
    std::vector<casadi_int> iw_;
    std::vector<double> w_;
    std::vector<std::vector<double>> out_;
};

/// Slots of the generated-function table, one table row per stage type.
enum FunctionSlot
{
    DYN_FUN = 0,       // <m>_dyn_disc_phi_fun            (x, u, p)        -> phi
    DYN_FUN_JAC,       // <m>_dyn_disc_phi_fun_jac        (x, u, p)        -> phi, jac_ux^T
    DYN_FUN_JAC_HESS,  // <m>_dyn_disc_phi_fun_jac_hess   (x, u, pi, p)    -> phi, jac^T, tril hess
    Y_FUN,             // <m>_cost_y*_fun                 (x, u, z, t, p)  -> y
    Y_FUN_JAC,         // <m>_cost_y*_fun_jac_ut_xt       (x, u, z, t, p)  -> y, jac_ux^T, dy_dz
    Y_HESS,            // <m>_cost_y*_hess                (x, u, z, seed, t, p) -> hess
    EXT_FUN,           // <m>_cost_ext_cost*_fun          (x, u, z, p)     -> l
    EXT_FUN_JAC,       // <m>_cost_ext_cost*_fun_jac      (x, u, z, p)     -> l, grad_uxz
    EXT_FUN_JAC_HESS,  // <m>_cost_ext_cost*_fun_jac_hess (x, u, z, p)     -> l, grad, tril hess_ux,
                       // ...
    H_FUN,             // <m>_constr_h*_fun               (x, u, z, p)     -> h
    H_FUN_JAC,         // <m>_constr_h*_fun_jac_uxt_zt    (x, u, z, p)     -> h, jac_ux^T, jac_z^T
    H_FUN_JAC_HESS,  // <m>_constr_h*_fun_jac_uxt_zt_hess (x, u, lam, z, p) -> h, jac^T, tril hess,
                     // ...
    N_SLOTS
};
enum StageType
{
    STAGE_INITIAL = 0,
    STAGE_PATH = 1,
    STAGE_TERMINAL = 2
};
enum CostType
{
    COST_NONE = 0,
    COST_LINEAR_LS = 1,
    COST_NONLINEAR_LS = 2,
    COST_EXTERNAL = 3
};

/// Function table provided by the generated glue code (entries may be null).
struct FunctionTable
{
    const CasadiFunctionDef *fun[3][N_SLOTS];
};

/// Numeric + structural data of one shooting node.
struct Stage
{
    int type = STAGE_PATH;
    int nx = 0, nu = 0, nx_next = 0, np = 0;
    // cost: 0.5 * cost_scaling * || y - yref ||_W^2   (LS)   or   cost_scaling * l   (EXTERNAL)
    int cost_type = COST_NONE, ny = 0;
    double cost_scaling = 1., t = 0.;
    std::vector<double> W, yref, Vx, Vu;  // column-major
    // constraints, stacked as [u[idxbu]; x[idxbx]; C x + D u; h(x, u, p)]
    int nbu = 0, nbx = 0, ng = 0, nh = 0;
    std::vector<int> idxbu, idxbx;
    std::vector<double> C, D, lb, ub;  // lb/ub stacked like the rows
    // row r -> fatrop equality column (target >= 0) or inequality column (-target-1)
    std::vector<int> target;
    int neq = 0, nineq = 0;
    std::vector<double> p, x_init, u_init;
    // workspace
    std::vector<double> y, r, Wr, Jt, JtW, lam_h, grad;

    int nv() const { return nu + nx; }
    int ni() const { return nbu + nbx + ng + nh; }
};

/// The acados OCP as seen by fatrop: stage data plus one evaluator per generated function.
class AcadosFatropProblem
{
 public:
    AcadosFatropProblem(const FunctionTable &table, int N, bool exact_hessian)
        : N_(N), exact_hessian_(exact_hessian), stages_(N + 1)
    {
        for (int s = 0; s < 3; ++s)
            for (int f = 0; f < N_SLOTS; ++f)
                if (table.fun[s][f]) evals_[s][f].reset(new CasadiEval(*table.fun[s][f]));
    }

    int N() const { return N_; }
    Stage &stage(int k) { return stages_[k]; }
    const Stage &stage(int k) const { return stages_[k]; }
    bool exact_hessian() const { return exact_hessian_; }

    /// Fix the row -> (eq / ineq) assignment; call after all setup_stage calls.
    void finalize()
    {
        for (int k = 0; k <= N_; ++k)
        {
            Stage &s = stages_[k];
            s.nx_next = (k < N_) ? stages_[k + 1].nx : 0;
            const int nv = s.nv();
            s.y.resize(s.ny);
            s.r.resize(s.ny);
            s.Wr.resize(s.ny);
            s.Jt.resize(nv * s.ny);
            s.JtW.resize(nv * s.ny);
            s.lam_h.resize(s.nh);
            s.grad.resize(nv);
            if (s.x_init.size() != (size_t) s.nx) s.x_init.assign(s.nx, 0.);
            if (s.u_init.size() != (size_t) s.nu) s.u_init.assign(s.nu, 0.);
            if (s.p.size() != (size_t) s.np) s.p.assign(s.np, 0.);
        }
    }

    // --------------------------------------------------------------------- dynamics
    void eval_b(int k, const double *x_next, const double *u, const double *x, double *res)
    {
        const Stage &s = stages_[k];
        CasadiEval &f = *get(s.type, DYN_FUN);
        f.set_in(0, x);
        f.set_in(1, u);
        f.set_in(2, s.p.data());
        f.call();
        f.dense(0, res);
        for (int i = 0; i < s.nx_next; ++i) res[i] -= x_next[i];
    }
    void eval_BAbt(int k, const double *u, const double *x, MAT *BAbt)
    {
        const Stage &s = stages_[k];
        CasadiEval &f = *get(s.type, DYN_FUN_JAC);
        f.set_in(0, x);
        f.set_in(1, u);
        f.set_in(2, s.p.data());
        f.call();
        blasfeo_gese_wrap(s.nv(), s.nx_next, 0., BAbt, 0, 0);
        f.add_to(1, BAbt, 0, 0, 1., false);
    }

    // --------------------------------------------------------------------- cost
    double eval_L(int k, double obj_scale, const double *u, const double *x)
    {
        Stage &s = stages_[k];
        const double scale = obj_scale * s.cost_scaling;
        switch (s.cost_type)
        {
            case COST_LINEAR_LS:
            case COST_NONLINEAR_LS:
                ls_residual(k, u, x, false);
                return 0.5 * scale * dot(s.r.data(), s.Wr.data(), s.ny);
            case COST_EXTERNAL:
            {
                CasadiEval &f = *get(s.type, EXT_FUN);
                set_ext_inputs(f, s, u, x);
                f.call();
                double l;
                f.dense(0, &l);
                return scale * l;
            }
            default:
                return 0.;
        }
    }
    void eval_rq(int k, double obj_scale, const double *u, const double *x, double *rq)
    {
        Stage &s = stages_[k];
        const int nv = s.nv();
        const double scale = obj_scale * s.cost_scaling;
        for (int i = 0; i < nv; ++i) rq[i] = 0.;
        switch (s.cost_type)
        {
            case COST_LINEAR_LS:
            case COST_NONLINEAR_LS:
                ls_residual(k, u, x, true);
                for (int j = 0; j < s.ny; ++j)
                    for (int i = 0; i < nv; ++i) rq[i] += scale * s.Jt[i + nv * j] * s.Wr[j];
                break;
            case COST_EXTERNAL:
            {
                CasadiEval &f = *get(s.type, EXT_FUN_JAC);
                set_ext_inputs(f, s, u, x);
                f.call();
                f.for_each_nz(1,
                              [&](int r, int, double v)
                              {
                                  if (r < nv) rq[r] += scale * v;
                              });
                break;
            }
            default:
                break;
        }
    }

    // --------------------------------------------------------------------- constraints
    /// Equality residuals (row value - lb) and inequality values.
    void eval_g(int k, const double *u, const double *x, double *geq, double *gineq)
    {
        Stage &s = stages_[k];
        int r = 0;
        auto put = [&](double v)
        {
            const int t = s.target[r];
            if (t >= 0)
                geq[t] = v - s.lb[r];
            else
                gineq[-t - 1] = v;
            ++r;
        };
        for (int i = 0; i < s.nbu; ++i) put(u[s.idxbu[i]]);
        for (int i = 0; i < s.nbx; ++i) put(x[s.idxbx[i]]);
        for (int i = 0; i < s.ng; ++i)
        {
            double v = 0.;
            for (int j = 0; j < s.nx; ++j) v += s.C[i + s.ng * j] * x[j];
            for (int j = 0; j < s.nu; ++j) v += s.D[i + s.ng * j] * u[j];
            put(v);
        }
        if (s.nh > 0)
        {
            CasadiEval &f = *get(s.type, H_FUN);
            set_h_inputs(f, s, u, x, 4);
            f.call();
            f.dense(0, s.lam_h.data());  // lam_h used as scratch
            for (int i = 0; i < s.nh; ++i) put(s.lam_h[i]);
        }
    }
    void eval_Ggt(int k, const double *u, const double *x, MAT *Geq, MAT *Gineq)
    {
        Stage &s = stages_[k];
        const int nv = s.nv();
        if (s.neq) blasfeo_gese_wrap(nv, s.neq, 0., Geq, 0, 0);
        if (s.nineq) blasfeo_gese_wrap(nv, s.nineq, 0., Gineq, 0, 0);
        auto el = [&](int row, int var) -> double &
        {
            const int t = s.target[row];
            return t >= 0 ? blasfeo_matel_wrap(Geq, var, t) :
                            blasfeo_matel_wrap(Gineq, var, -t - 1);
        };
        int r = 0;
        for (int i = 0; i < s.nbu; ++i, ++r) el(r, s.idxbu[i]) = 1.;
        for (int i = 0; i < s.nbx; ++i, ++r) el(r, s.nu + s.idxbx[i]) = 1.;
        for (int i = 0; i < s.ng; ++i, ++r)
        {
            for (int j = 0; j < s.nu; ++j) el(r, j) = s.D[i + s.ng * j];
            for (int j = 0; j < s.nx; ++j) el(r, s.nu + j) = s.C[i + s.ng * j];
        }
        if (s.nh > 0)
        {
            CasadiEval &f = *get(s.type, H_FUN_JAC);
            set_h_inputs(f, s, u, x, 3);
            f.call();
            f.for_each_nz(1, [&](int var, int hrow, double v) { el(r + hrow, var) = v; });
        }
    }
    void get_bounds(int k, double *lower, double *upper) const
    {
        const Stage &s = stages_[k];
        for (int r = 0; r < s.ni(); ++r)
            if (s.target[r] < 0)
            {
                lower[-s.target[r] - 1] = s.lb[r];
                upper[-s.target[r] - 1] = s.ub[r];
            }
    }

    // --------------------------------------------------------------------- Lagrangian Hessian
    void eval_RSQrqt(int k, double obj_scale, const double *u, const double *x,
                     const double *lam_dyn, const double *lam_eq, const double *lam_ineq, MAT *H)
    {
        Stage &s = stages_[k];
        const int nv = s.nv();
        const double scale = obj_scale * s.cost_scaling;
        blasfeo_gese_wrap(nv, nv, 0., H, 0, 0);

        // cost
        if (s.cost_type == COST_LINEAR_LS || s.cost_type == COST_NONLINEAR_LS)
        {
            ls_residual(k, u, x, true);
            // JtW = Jt * W ; H += scale * JtW * Jt^T
            for (int j = 0; j < s.ny; ++j)
                for (int i = 0; i < nv; ++i)
                {
                    double v = 0.;
                    for (int l = 0; l < s.ny; ++l) v += s.Jt[i + nv * l] * s.W[l + s.ny * j];
                    s.JtW[i + nv * j] = v;
                }
            for (int j = 0; j < nv; ++j)
                for (int i = 0; i < nv; ++i)
                {
                    double v = 0.;
                    for (int l = 0; l < s.ny; ++l) v += s.JtW[i + nv * l] * s.Jt[j + nv * l];
                    blasfeo_matel_wrap(H, i, j) += scale * v;
                }
            if (exact_hessian_ && s.cost_type == COST_NONLINEAR_LS)
            {
                CasadiEval &f = *get(s.type, Y_HESS);
                f.set_in(0, x);
                f.set_in(1, u);
                f.set_in(2, nullptr);
                f.set_in(3, s.Wr.data());
                f.set_in(4, &s.t);
                f.set_in(5, s.p.data());
                f.call();
                f.add_to(0, H, 0, 0, scale, false);
            }
        }
        else if (s.cost_type == COST_EXTERNAL)
        {
            CasadiEval &f = *get(s.type, EXT_FUN_JAC_HESS);
            set_ext_inputs(f, s, u, x);
            f.call();
            f.add_to(2, H, 0, 0, scale, true);
        }

        if (!exact_hessian_) return;

        // dynamics: sum_i lam_dyn_i * hess(phi_i)
        if (k < N_)
        {
            CasadiEval &f = *get(s.type, DYN_FUN_JAC_HESS);
            f.set_in(0, x);
            f.set_in(1, u);
            f.set_in(2, lam_dyn);
            f.set_in(3, s.p.data());
            f.call();
            f.add_to(2, H, 0, 0, 1., true);
        }

        // nonlinear constraints
        if (s.nh > 0)
        {
            const int r0 = s.nbu + s.nbx + s.ng;
            for (int i = 0; i < s.nh; ++i)
            {
                const int t = s.target[r0 + i];
                s.lam_h[i] = t >= 0 ? lam_eq[t] : lam_ineq[-t - 1];
            }
            CasadiEval &f = *get(s.type, H_FUN_JAC_HESS);
            f.set_in(0, x);
            f.set_in(1, u);
            f.set_in(2, s.lam_h.data());
            f.set_in(3, nullptr);
            f.set_in(4, s.p.data());
            f.call();
            f.add_to(2, H, 0, 0, 1., true);
        }
    }

 private:
    CasadiEval *get(int type, int slot)
    {
        CasadiEval *e = evals_[type][slot].get();
        if (!e)
            throw std::runtime_error("acados_fatrop: generated function missing (stage type " +
                                     std::to_string(type) + ", slot " + std::to_string(slot) + ")");
        return e;
    }
    static double dot(const double *a, const double *b, int n)
    {
        double v = 0.;
        for (int i = 0; i < n; ++i) v += a[i] * b[i];
        return v;
    }
    void set_ext_inputs(CasadiEval &f, const Stage &s, const double *u, const double *x)
    {
        f.set_in(0, x);
        f.set_in(1, u);
        f.set_in(2, nullptr);
        f.set_in(3, s.p.data());
    }
    void set_h_inputs(CasadiEval &f, const Stage &s, const double *u, const double *x, int)
    {
        f.set_in(0, x);
        f.set_in(1, u);
        f.set_in(2, nullptr);
        f.set_in(3, s.p.data());
    }
    /// r = y - yref, Wr = W r and (with_jac) Jt = dy/d[u;x]^T.
    void ls_residual(int k, const double *u, const double *x, bool with_jac)
    {
        Stage &s = stages_[k];
        const int nv = s.nv();
        if (s.cost_type == COST_LINEAR_LS)
        {
            for (int i = 0; i < s.ny; ++i)
            {
                double v = 0.;
                for (int j = 0; j < s.nx; ++j) v += s.Vx[i + s.ny * j] * x[j];
                for (int j = 0; j < s.nu; ++j) v += s.Vu[i + s.ny * j] * u[j];
                s.y[i] = v;
            }
            if (with_jac)
                for (int i = 0; i < s.ny; ++i)
                {
                    for (int j = 0; j < s.nu; ++j) s.Jt[j + nv * i] = s.Vu[i + s.ny * j];
                    for (int j = 0; j < s.nx; ++j) s.Jt[s.nu + j + nv * i] = s.Vx[i + s.ny * j];
                }
        }
        else
        {
            CasadiEval &f = *get(s.type, with_jac ? Y_FUN_JAC : Y_FUN);
            f.set_in(0, x);
            f.set_in(1, u);
            f.set_in(2, nullptr);
            f.set_in(3, &s.t);
            f.set_in(4, s.p.data());
            f.call();
            f.dense(0, s.y.data());
            if (with_jac) f.dense(1, s.Jt.data());
        }
        for (int i = 0; i < s.ny; ++i) s.r[i] = s.y[i] - s.yref[i];
        for (int i = 0; i < s.ny; ++i)
        {
            double v = 0.;
            for (int j = 0; j < s.ny; ++j) v += s.W[i + s.ny * j] * s.r[j];
            s.Wr[i] = v;
        }
    }

    int N_;
    bool exact_hessian_;
    std::vector<Stage> stages_;
    std::unique_ptr<CasadiEval> evals_[3][N_SLOTS];
};
}  // namespace acados_fatrop

namespace fatrop
{
/**
 * NlpOcpTpl specialization for acados problems. Implements the Nlp<OcpType> interface directly
 * on top of AcadosFatropProblem: no virtual stage callbacks, the horizon loops call the
 * acados-generated functions of the matching stage type.
 */
template <>
class NlpOcpTpl<AcadosOcpTag> : public Nlp<OcpType>
{
    typedef ProblemInfo<OcpType> OcpInfo;
    typedef acados_fatrop::AcadosFatropProblem Problem;

 public:
    explicit NlpOcpTpl(const std::shared_ptr<Problem> &prob)
        : prob_(prob), ocp_dims_(make_dims(*prob)), nlp_dims_(make_nlp_dims(ocp_dims_))
    {
    }
    const NlpDims &nlp_dims() const override { return nlp_dims_; }
    const ProblemDims<OcpType> &problem_dims() const override { return ocp_dims_; }

    Index eval_lag_hess(const OcpInfo &info, const Scalar objective_scale,
                        const VecRealView &primal_x, const VecRealView &primal_s,
                        const VecRealView &lam, Hessian<OcpType> &hess) override
    {
        const Scalar *xp = primal_x.data();
        const Scalar *lp = lam.data();
        for (Index k = 0; k < info.dims.K; k++)
            prob_->eval_RSQrqt(k, objective_scale, xp + info.offsets_primal_u[k],
                               xp + info.offsets_primal_x[k],
                               k != info.dims.K - 1 ? lp + info.offsets_g_eq_dyn[k] : nullptr,
                               lp + info.offsets_g_eq_path[k], lp + info.offsets_g_eq_slack[k],
                               &hess.RSQrqt[k].mat());
        return 0;
    }
    Index eval_constr_jac(const OcpInfo &info, const VecRealView &primal_x,
                          const VecRealView &primal_s, Jacobian<OcpType> &jac) override
    {
        const Scalar *xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const Scalar *u = xp + info.offsets_primal_u[k];
            const Scalar *x = xp + info.offsets_primal_x[k];
            prob_->eval_Ggt(k, u, x, &jac.Gg_eqt[k].mat(), &jac.Gg_ineqt[k].mat());
            if (k != info.dims.K - 1) prob_->eval_BAbt(k, u, x, &jac.BAbt[k].mat());
        }
        return 0;
    }
    Index eval_constraint_violation(const OcpInfo &info, const VecRealView &primal_x,
                                    const VecRealView &primal_s, VecRealView &res) override
    {
        const Scalar *xp = primal_x.data();
        Scalar *rp = res.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const Scalar *u = xp + info.offsets_primal_u[k];
            const Scalar *x = xp + info.offsets_primal_x[k];
            prob_->eval_g(k, u, x, rp + info.offsets_g_eq_path[k], rp + info.offsets_g_eq_slack[k]);
            if (k != info.dims.K - 1)
                prob_->eval_b(k, xp + info.offsets_primal_x[k + 1], u, x,
                              rp + info.offsets_g_eq_dyn[k]);
        }
        res.block(info.number_of_g_eq_slack, info.offset_g_eq_slack) =
            res.block(info.number_of_g_eq_slack, info.offset_g_eq_slack) -
            primal_s.block(info.number_of_g_eq_slack, 0);
        return 0;
    }
    Index eval_objective_gradient(const OcpInfo &info, const Scalar objective_scale,
                                  const VecRealView &primal_x, const VecRealView &primal_s,
                                  VecRealView &grad_x, VecRealView &grad_s) override
    {
        grad_s.block(info.number_of_g_eq_slack, 0) = 0;
        const Scalar *xp = primal_x.data();
        Scalar *gp = grad_x.data();
        for (Index k = 0; k < info.dims.K; k++)
            prob_->eval_rq(k, objective_scale, xp + info.offsets_primal_u[k],
                           xp + info.offsets_primal_x[k], gp + info.offsets_tangent_u[k]);
        return 0;
    }
    Index eval_objective(const OcpInfo &info, const Scalar objective_scale,
                         const VecRealView &primal_x, const VecRealView &primal_s,
                         Scalar &res) override
    {
        res = 0;
        const Scalar *xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
            res += prob_->eval_L(k, objective_scale, xp + info.offsets_primal_u[k],
                                 xp + info.offsets_primal_x[k]);
        return 0;
    }
    Index get_bounds(const OcpInfo &info, VecRealView &lower_bounds,
                     VecRealView &upper_bounds) override
    {
        if (info.number_of_slack_variables == 0) return 0;
        for (Index k = 0; k < info.dims.K; k++)
            prob_->get_bounds(k, lower_bounds.data() + info.offsets_slack[k],
                              upper_bounds.data() + info.offsets_slack[k]);
        return 0;
    }
    Index get_initial_primal(const OcpInfo &info, VecRealView &primal_x) override
    {
        Scalar *xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const acados_fatrop::Stage &s = prob_->stage(k);
            for (int i = 0; i < s.nu; ++i) xp[info.offsets_primal_u[k] + i] = s.u_init[i];
            for (int i = 0; i < s.nx; ++i) xp[info.offsets_primal_x[k] + i] = s.x_init[i];
        }
        return 0;
    }
    void get_primal_damping(const OcpInfo &info, VecRealView &damping) override { damping = 0; }
    void apply_jacobian_s_transpose(const OcpInfo &info, const VecRealView &multipliers,
                                    const Scalar alpha, const VecRealView &y,
                                    VecRealView &out) override
    {
        out = alpha * y;
        out.block(info.number_of_slack_variables, 0) =
            out.block(info.number_of_slack_variables, 0) -
            multipliers.block(info.number_of_slack_variables, info.offset_g_eq_slack);
    }
    void apply_retraction(const OcpInfo &info, const VecRealView &primal_x,
                          const VecRealView &delta_primal_x, const Scalar alpha,
                          VecRealView &primal_x_next) override
    {
        // acados states/controls are Euclidean: tangent offsets == primal offsets.
        primal_x_next = primal_x + alpha * delta_primal_x;
    }

 private:
    static ProblemDims<OcpType> make_dims(const Problem &p)
    {
        const Index K = p.N() + 1;
        std::vector<Index> nu(K), nx(K), ng(K), ng_ineq(K);
        for (Index k = 0; k < K; k++)
        {
            nu[k] = p.stage(k).nu;
            nx[k] = p.stage(k).nx;
            ng[k] = p.stage(k).neq;
            ng_ineq[k] = p.stage(k).nineq;
        }
        return ProblemDims<OcpType>(K, nu, nx, ng, ng_ineq);
    }
    static NlpDims make_nlp_dims(const ProblemDims<OcpType> &d)
    {
        Index nvar = 0, neq = 0, nineq = 0;
        for (Index k = 0; k < d.K; k++)
        {
            nvar += d.number_of_controls[k] + d.number_of_states[k];
            neq += d.number_of_eq_constraints[k] + d.number_of_ineq_constraints[k];
            if (k != d.K - 1) neq += d.number_of_states[k + 1];
            nineq += d.number_of_ineq_constraints[k];
        }
        return NlpDims(nvar, neq, nineq);
    }

    std::shared_ptr<Problem> prob_;
    ProblemDims<OcpType> ocp_dims_;
    NlpDims nlp_dims_;
};
}  // namespace fatrop

#endif  // ACADOS_FATROP_NLP_HPP_
