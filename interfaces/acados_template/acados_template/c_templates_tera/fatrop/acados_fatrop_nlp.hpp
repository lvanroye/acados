/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

// Native fatrop backend for acados OCPs.
//
// acados generates one set of CasADi functions per *stage type* (initial / path / terminal), e.g.
// `<model>_dyn_disc_phi_fun_jac_hess`, `<model>_cost_y_fun_jac_ut_xt`,
// `<model>_constr_h_fun_jac_uxt_zt_hess`, ... AcadosNlp implements fatrop's Nlp<OcpType> interface
// on top of them: the horizon loops evaluate the functions of the matching stage type with
// stage-wise data (p, yref, W, bounds), so nothing is unrolled or duplicated per time step.
//
// Conventions shared by acados' generated functions and fatrop:
//   - variables of a stage are ordered [u; x]
//   - Jacobians are returned transposed, (nu+nx) x n_out   (acados "jac_uxt", fatrop "Ggt")
//   - Lagrangian L = f + lam^T c                           (+ sign on every multiplier)
//
// Memory is allocated in setup_stage() / finalize() only; the evaluation and solve paths do not
// allocate.

#ifndef ACADOS_FATROP_NLP_HPP_
#define ACADOS_FATROP_NLP_HPP_

#include <algorithm>
#include <climits>
#include <cmath>
#include <fatrop/fatrop.hpp>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <vector>

namespace acados_fatrop
{
using fatrop::blasfeo_gese_wrap;
using fatrop::Hessian;
using fatrop::Index;
using fatrop::Jacobian;
using fatrop::NlpDims;
using fatrop::OcpType;
using fatrop::ProblemDims;
using fatrop::ProblemInfo;
using fatrop::Scalar;
using fatrop::VecRealView;

// acados generates CasADi code with casadi_int = int (enforced by AcadosCodeGenOptions).
typedef int casadi_int;

/// Raw symbols of one CasADi-generated C function.
struct CasadiFunctionDef
{
    int (*eval)(const double** arg, double** res, casadi_int* iw, double* w, int mem);
    int (*work)(casadi_int* sz_arg, casadi_int* sz_res, casadi_int* sz_iw, casadi_int* sz_w);
    const casadi_int* (*sparsity_out)(casadi_int i);
    casadi_int (*n_out)(void);
};

/// Owns the work arrays of one generated function. Inputs are dense vectors passed by pointer
/// (nullptr for the empty z); outputs are kept in CasADi's sparse (nonzeros-only) format and
/// scattered where needed.
class CasadiEval
{
 public:
    explicit CasadiEval(const CasadiFunctionDef& def) : def_(def)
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
            const casadi_int* sp = def_.sparsity_out(i);
            Pattern& pt = sp_[i];
            pt.nrow = sp[0];
            pt.ncol = sp[1];
            pt.dense = pt.ncol > 0 && sp[2] == 1;
            if (!pt.dense)
            {
                pt.colind = sp + 2;
                pt.row = sp + 3 + pt.ncol;
            }
            out_[i].resize(pt.dense ? pt.nrow * pt.ncol : sp[2 + pt.ncol]);
            res_[i] = out_[i].data();
        }
    }
    void call(std::initializer_list<const double*> args)
    {
        int i = 0;
        for (const double* a : args) arg_[i++] = a;
        if (def_.eval(arg_.data(), res_.data(), iw_.data(), w_.data(), 0))
            throw std::runtime_error("acados_fatrop: CasADi function evaluation failed");
    }
    /// f(row, col, value) for every structural nonzero of output i.
    template <typename F>
    void for_each_nz(int i, F&& f) const
    {
        const Pattern& pt = sp_[i];
        const double* nz = out_[i].data();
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
    void dense(int i, double* dst) const
    {
        const casadi_int nrow = sp_[i].nrow;
        for (casadi_int j = 0; j < nrow * sp_[i].ncol; ++j) dst[j] = 0.;
        for_each_nz(i, [&](casadi_int r, casadi_int c, double v) { dst[r + nrow * c] = v; });
    }
    /// Copy output i into M, as acados' d_cvt_casadi_to_dmat.
    void to_dmat(int i, MAT* M)
    {
        const Pattern& pt = sp_[i];
        if (pt.dense) return blasfeo_pack_dmat(pt.nrow, pt.ncol, out_[i].data(), pt.nrow, M, 0, 0);
        blasfeo_dgese(pt.nrow, pt.ncol, 0., M, 0, 0);
        for_each_nz(i, [&](casadi_int r, casadi_int c, double v) { BLASFEO_DMATEL(M, r, c) = v; });
    }
    /// Lower triangle of M += alpha * lower triangle of output i.
    void add_lower_to(int i, MAT* M, double alpha) const
    {
        for_each_nz(i,
                    [&](casadi_int r, casadi_int c, double v)
                    {
                        if (r >= c) BLASFEO_DMATEL(M, r, c) += alpha * v;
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
    std::vector<const double*> arg_;
    std::vector<double*> res_;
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
    EXT_FUN_JAC_HESS,  // <m>_cost_ext_cost*_fun_jac_hess (x, u, z, p)     -> l, grad, tril hess_ux
    H_FUN,             // <m>_constr_h*_fun               (x, u, z, p)     -> h
    H_FUN_JAC,         // <m>_constr_h*_fun_jac_uxt_zt    (x, u, z, p)     -> h, jac_ux^T, jac_z^T
    H_FUN_JAC_HESS,    // <m>_constr_h*_fun_jac_uxt_zt_hess (x, u, lam, z, p) -> h, jac^T, tril hess
    N_SLOTS
};
enum CostType
{
    COST_LINEAR_LS = 1,
    COST_NONLINEAR_LS = 2,
    COST_EXTERNAL = 3
};

/// Function table provided by the generated code (entries may be null), indexed by stage type
/// (0 initial, 1 path, 2 terminal) and slot.
struct FunctionTable
{
    const CasadiFunctionDef* fun[3][N_SLOTS];
};

/// BLASFEO matrix / vector owning its memory, (re)allocated in setup_stage() only.
struct DMat : blasfeo_dmat
{
    DMat() : blasfeo_dmat() {}
    DMat(const DMat&) = delete;
    ~DMat()
    {
        if (mem) blasfeo_free_dmat(this);
    }
    void alloc(int m, int n)
    {
        if (mem) blasfeo_free_dmat(this);
        blasfeo_allocate_dmat(m, n, this);
    }
};
struct DVec : blasfeo_dvec
{
    DVec() : blasfeo_dvec() {}
    DVec(const DVec&) = delete;
    ~DVec()
    {
        if (mem) blasfeo_free_dvec(this);
    }
    void alloc(int m)
    {
        if (mem) blasfeo_free_dvec(this);
        blasfeo_allocate_dvec(m, this);
    }
};

/// Numeric + structural data of one shooting node.
struct Stage
{
    int nu = 0;
    // cost: 0.5 * cost_scaling * || y - yref ||_W^2   (LS)   or   cost_scaling * l   (EXTERNAL)
    int cost_type = 0, ny = 0;
    double cost_scaling = 1., t = 0.;
    // constraint rows, stacked as [u[idxbu]; x[idxbx]; C x + D u; h(x, u, p)]
    int nbu = 0, nbx = 0, ng = 0, nh = 0;
    std::vector<int> idxbu, idxbx;
    std::vector<double> C, D, lb, ub;  // lb/ub stacked like the rows
    // row r -> fatrop equality column (target >= 0), inequality column (-target-1) or, if both
    // bounds are infinite, no column (FREE; acados masks such rows)
    static constexpr int FREE = INT_MIN;
    std::vector<int> target;
    int neq = 0, nineq = 0;
    std::vector<double> p, x, u;  // parameters, primal iterate (initial guess / solution)
    // LS cost (names as in acados' ocp_nlp_cost_nls): Jt = dy/d[u;x]^T ([Vu Vx]^T for LINEAR_LS),
    // res = y - y_ref, tmp_ny = W res, tmp_nv_ny = Jt W_chol, all at the point ux
    DMat W, W_chol, Jt, tmp_nv_ny;
    DVec y_ref, W_chol_diag, ux, res, tmp_ny;
    bool outer_hess_is_diag = false, ls_valid = false;
    std::vector<double> lam_h;  // scratch

    int nv() const { return nu + int(x.size()); }
    /// Entry of row r in fatrop's equality / inequality vectors (0 if FREE).
    double at(int r, const double* eq, const double* ineq) const
    {
        const int t = target[r];
        return t >= 0 ? eq[t] : t == FREE ? 0. : ineq[-t - 1];
    }
    int ni() const { return nbu + nbx + ng + nh; }
};

/// The acados OCP as seen by fatrop: stage data plus one evaluator per generated function.
class AcadosFatropProblem
{
 public:
    AcadosFatropProblem(const FunctionTable& table, int N, int nx, int np, bool exact_hessian)
        : N_(N), nx_(nx), np_(np), exact_hessian_(exact_hessian), stages_(N + 1)
    {
        for (int s = 0; s < 3; ++s)
            for (int f = 0; f < N_SLOTS; ++f)
                if (table.fun[s][f]) evals_[s][f].reset(new CasadiEval(*table.fun[s][f]));
    }

    int N() const { return N_; }
    int np() const { return np_; }
    Stage& stage(int k) { return stages_.at(k); }

    /// Allocate node k; numeric data is set afterwards (bounds default to +-inf).
    void setup_stage(int k, int nu, int cost_type, int ny, int nbu, const int* idxbu, int nbx,
                     const int* idxbx, int ng, int nh)
    {
        Stage& s = stage(k);
        s.nu = nu;
        s.cost_type = cost_type;
        s.ny = ny;
        s.nbu = nbu;
        s.nbx = nbx;
        s.ng = ng;
        s.nh = nh;
        s.idxbu.assign(idxbu, idxbu + nbu);
        s.idxbx.assign(idxbx, idxbx + nbx);
        const int nv = nu + nx_;
        s.lb.assign(s.ni(), -INFINITY);
        s.ub.assign(s.ni(), INFINITY);
        s.target.resize(s.ni());
        s.W.alloc(ny, ny);
        s.W_chol.alloc(ny, ny);
        s.Jt.alloc(nv, ny);
        s.tmp_nv_ny.alloc(nv, ny);
        for (DVec* v : {&s.y_ref, &s.W_chol_diag, &s.res, &s.tmp_ny}) v->alloc(ny);
        s.ux.alloc(nv);
        s.C.assign(ng * nx_, 0.);
        s.D.assign(ng * nu, 0.);
        s.p.assign(np_, 0.);
        s.x.assign(nx_, 0.);
        s.u.assign(nu, 0.);
        s.lam_h.assign(nh, 0.);
    }

    /// Set W (column-major) of node k and update its factorization, as acados' LS/NLS cost.
    void set_W(int k, const double* W)
    {
        Stage& s = stage(k);
        const int ny = s.ny;
        blasfeo_pack_dmat(ny, ny, const_cast<double*>(W), ny, &s.W, 0, 0);
        // detect if outer hess is diag (only for ny > 4, use BLASFEO matrices for small ny)
        s.outer_hess_is_diag = ny > 4;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < ny; ++i)
                if (i != j && W[i + ny * j] != 0.) s.outer_hess_is_diag = false;
        if (s.outer_hess_is_diag)
            // store only diagonal element of W_chol
            for (int i = 0; i < ny; ++i)
                BLASFEO_DVECEL(&s.W_chol_diag, i) = std::sqrt(BLASFEO_DMATEL(&s.W, i, i));
        else
            blasfeo_dpotrf_l(ny, &s.W, 0, 0, &s.W_chol, 0, 0);
    }

    /// Fix the row -> (equality / inequality / free) assignment from the current bounds (rows with
    /// lb == ub become equalities) and check that all needed generated functions exist.
    void finalize()
    {
        for (int k = 0; k <= N_; ++k)
        {
            Stage& s = stages_[k];
            s.neq = s.nineq = 0;
            for (int r = 0; r < s.ni(); ++r)
                s.target[r] = is_free(s, r)     ? Stage::FREE :
                              is_equality(s, r) ? s.neq++ :
                                                  -(++s.nineq);
            const bool dyn = k < N_, nls = s.cost_type == COST_NONLINEAR_LS;
            const bool ext = s.cost_type == COST_EXTERNAL, con = s.nh > 0, ex = exact_hessian_;
            const bool needed[N_SLOTS] = {dyn, dyn, dyn && ex, nls, nls, nls && ex,
                                          ext, ext, ext,       con, con, con && ex};
            for (int f = 0; f < N_SLOTS; ++f)
                if (needed[f] && !evals_[stage_type(k)][f])
                    throw std::runtime_error("acados_fatrop: generated function missing");
        }
    }
    /// Rows must keep the equality / inequality / free structure fixed in finalize().
    bool structure_unchanged() const
    {
        for (const Stage& s : stages_)
            for (int r = 0; r < s.ni(); ++r)
                if (is_equality(s, r) != (s.target[r] >= 0) ||
                    is_free(s, r) != (s.target[r] == Stage::FREE))
                    return false;
        return true;
    }
    void invalidate_cache()
    {
        for (Stage& s : stages_) s.ls_valid = false;
    }

    // --------------------------------------------------------------------- dynamics
    void eval_b(int k, const double* x_next, const double* u, const double* x, double* res)
    {
        eval(k, DYN_FUN, {x, u, stages_[k].p.data()}).dense(0, res);
        for (int i = 0; i < nx_; ++i) res[i] -= x_next[i];
    }
    void eval_BAbt(int k, const double* u, const double* x, MAT* BAbt)
    {
        eval(k, DYN_FUN_JAC, {x, u, stages_[k].p.data()}).to_dmat(1, BAbt);
    }

    // --------------------------------------------------------------------- cost
    double eval_L(int k, double obj_scale, const double* u, const double* x)
    {
        Stage& s = stages_[k];
        const double scale = obj_scale * s.cost_scaling;
        if (s.cost_type == COST_EXTERNAL)
        {
            double l;
            eval(k, EXT_FUN, {x, u, nullptr, s.p.data()}).dense(0, &l);
            return scale * l;
        }
        ls_eval(k, u, x, false);
        // fun = 0.5 * res^T W res
        return 0.5 * scale * blasfeo_ddot(s.ny, &s.tmp_ny, 0, &s.res, 0);
    }
    /// Cost gradient of node k into rq[ri : ri + nv].
    void eval_rq(int k, double obj_scale, const double* u, const double* x, VEC* rq, int ri)
    {
        Stage& s = stages_[k];
        const int nv = s.nv();
        const double scale = obj_scale * s.cost_scaling;
        if (s.cost_type == COST_EXTERNAL)
        {
            blasfeo_dvecse(nv, 0., rq, ri);
            eval(k, EXT_FUN_JAC, {x, u, nullptr, s.p.data()})
                .for_each_nz(1,
                             [&](int r, int, double v)
                             {
                                 if (r < nv) BLASFEO_DVECEL(rq, ri + r) += scale * v;
                             });
            return;
        }
        ls_eval(k, u, x, true);
        // grad = Jt * tmp_ny
        blasfeo_dgemv_n(nv, s.ny, scale, &s.Jt, 0, 0, &s.tmp_ny, 0, 0., &s.ux, 0, rq, ri);
    }

    // --------------------------------------------------------------------- constraints
    /// Equality residuals (row value - lb) and inequality values.
    void eval_g(int k, const double* u, const double* x, double* geq, double* gineq)
    {
        Stage& s = stages_[k];
        int r = 0;
        auto put = [&](double v)
        {
            const int t = s.target[r];
            if (t >= 0)
                geq[t] = v - s.lb[r];
            else if (t != Stage::FREE)
                gineq[-t - 1] = v;
            ++r;
        };
        for (int i = 0; i < s.nbu; ++i) put(u[s.idxbu[i]]);
        for (int i = 0; i < s.nbx; ++i) put(x[s.idxbx[i]]);
        for (int i = 0; i < s.ng; ++i)
        {
            double v = 0.;
            for (int j = 0; j < nx_; ++j) v += s.C[i + s.ng * j] * x[j];
            for (int j = 0; j < s.nu; ++j) v += s.D[i + s.ng * j] * u[j];
            put(v);
        }
        if (s.nh > 0)
        {
            eval(k, H_FUN, {x, u, nullptr, s.p.data()}).dense(0, s.lam_h.data());
            for (int i = 0; i < s.nh; ++i) put(s.lam_h[i]);
        }
    }
    void eval_Ggt(int k, const double* u, const double* x, MAT* Geq, MAT* Gineq)
    {
        Stage& s = stages_[k];
        const int nv = s.nv();
        if (s.neq) blasfeo_gese_wrap(nv, s.neq, 0., Geq, 0, 0);
        if (s.nineq) blasfeo_gese_wrap(nv, s.nineq, 0., Gineq, 0, 0);
        auto set = [&](int row, int var, double v)
        {
            const int t = s.target[row];
            if (t >= 0)
                BLASFEO_DMATEL(Geq, var, t) = v;
            else if (t != Stage::FREE)
                BLASFEO_DMATEL(Gineq, var, -t - 1) = v;
        };
        int r = 0;
        for (int i = 0; i < s.nbu; ++i, ++r) set(r, s.idxbu[i], 1.);
        for (int i = 0; i < s.nbx; ++i, ++r) set(r, s.nu + s.idxbx[i], 1.);
        for (int i = 0; i < s.ng; ++i, ++r)
        {
            for (int j = 0; j < s.nu; ++j) set(r, j, s.D[i + s.ng * j]);
            for (int j = 0; j < nx_; ++j) set(r, s.nu + j, s.C[i + s.ng * j]);
        }
        if (s.nh > 0)
            eval(k, H_FUN_JAC, {x, u, nullptr, s.p.data()})
                .for_each_nz(1, [&](int var, int hrow, double v) { set(r + hrow, var, v); });
    }
    void get_bounds(int k, double* lower, double* upper) const
    {
        const Stage& s = stages_[k];
        for (int r = 0; r < s.ni(); ++r)
            if (s.target[r] < 0 && s.target[r] != Stage::FREE)
            {
                lower[-s.target[r] - 1] = s.lb[r];
                upper[-s.target[r] - 1] = s.ub[r];
            }
    }

    // --------------------------------------------------------------------- Lagrangian Hessian
    /// Contributions are added to the lower triangle, which is mirrored to the upper one at the end
    /// (fatrop reads the full matrix).
    void eval_RSQrqt(int k, double obj_scale, const double* u, const double* x,
                     const double* lam_dyn, const double* lam_eq, const double* lam_ineq, MAT* H)
    {
        Stage& s = stages_[k];
        const int nv = s.nv();
        const double scale = obj_scale * s.cost_scaling;
        blasfeo_gese_wrap(nv, nv, 0., H, 0, 0);

        // cost
        if (s.cost_type == COST_EXTERNAL)
            eval(k, EXT_FUN_JAC_HESS, {x, u, nullptr, s.p.data()}).add_lower_to(2, H, scale);
        else
        {
            ls_eval(k, u, x, true);
            // RSQrq = scaling * tmp_nv_ny * tmp_nv_ny^T
            blasfeo_dsyrk_ln(nv, s.ny, scale, &s.tmp_nv_ny, 0, 0, &s.tmp_nv_ny, 0, 0, 1., H, 0, 0,
                             H, 0, 0);
            // exact NLS: RSQrq += scaling * d2y/d[u;x]^2 (W res)
            if (exact_hessian_ && s.cost_type == COST_NONLINEAR_LS)
                eval(k, Y_HESS, {x, u, nullptr, s.tmp_ny.pa, &s.t, s.p.data()})
                    .add_lower_to(0, H, scale);
        }
        if (!exact_hessian_) return blasfeo_dtrtr_l(nv, H, 0, 0, H, 0, 0);

        // dynamics: sum_i lam_dyn_i * hess(phi_i)
        if (k < N_) eval(k, DYN_FUN_JAC_HESS, {x, u, lam_dyn, s.p.data()}).add_lower_to(2, H, 1.);

        // nonlinear constraints
        if (s.nh > 0)
        {
            const int r0 = s.nbu + s.nbx + s.ng;
            for (int i = 0; i < s.nh; ++i) s.lam_h[i] = s.at(r0 + i, lam_eq, lam_ineq);
            eval(k, H_FUN_JAC_HESS, {x, u, s.lam_h.data(), nullptr, s.p.data()})
                .add_lower_to(2, H, 1.);
        }
        blasfeo_dtrtr_l(nv, H, 0, 0, H, 0, 0);
    }

 private:
    int stage_type(int k) const { return k == N_ ? 2 : (k == 0 ? 0 : 1); }
    static bool is_equality(const Stage& s, int r)
    {
        return s.lb[r] == s.ub[r] && std::isfinite(s.lb[r]);
    }
    static bool is_free(const Stage& s, int r)
    {
        return s.lb[r] == -INFINITY && s.ub[r] == INFINITY;
    }
    /// Evaluate the generated function `slot` of node k's stage type.
    CasadiEval& eval(int k, int slot, std::initializer_list<const double*> args)
    {
        CasadiEval& f = *evals_[stage_type(k)][slot];
        f.call(args);
        return f;
    }
    /// LS residual res = y - y_ref and tmp_ny = W res; with_jac also Jt and tmp_nv_ny = Jt W_chol.
    /// The evaluation with Jacobian is cached per point, so objective, gradient and Hessian of an
    /// iterate share it.
    void ls_eval(int k, const double* u, const double* x, bool with_jac)
    {
        Stage& s = stages_[k];
        const int nv = s.nv(), ny = s.ny;
        if (s.ls_valid && std::equal(u, u + s.nu, s.ux.pa) &&
            std::equal(x, x + nx_, s.ux.pa + s.nu))
            return;
        s.ls_valid = with_jac;
        blasfeo_pack_dvec(s.nu, const_cast<double*>(u), 1, &s.ux, 0);
        blasfeo_pack_dvec(nx_, const_cast<double*>(x), 1, &s.ux, s.nu);
        if (s.cost_type == COST_LINEAR_LS)
            // res = Jt^T * ux - y_ref
            blasfeo_dgemv_t(nv, ny, 1., &s.Jt, 0, 0, &s.ux, 0, -1., &s.y_ref, 0, &s.res, 0);
        else
        {
            CasadiEval& f =
                eval(k, with_jac ? Y_FUN_JAC : Y_FUN, {x, u, nullptr, &s.t, s.p.data()});
            f.dense(0, s.res.pa);
            if (with_jac) f.to_dmat(1, &s.Jt);
            // res = res - y_ref
            blasfeo_daxpy(ny, -1., &s.y_ref, 0, &s.res, 0, &s.res, 0);
        }
        // tmp_ny = W * res
        blasfeo_dsymv_l(ny, 1., &s.W, 0, 0, &s.res, 0, 0., &s.y_ref, 0, &s.tmp_ny, 0);
        if (!with_jac) return;
        if (s.outer_hess_is_diag)
            // tmp_nv_ny = Jt * W_chol_diag
            blasfeo_dgemm_nd(nv, ny, 1., &s.Jt, 0, 0, &s.W_chol_diag, 0, 0., &s.Jt, 0, 0,
                             &s.tmp_nv_ny, 0, 0);
        else
            // tmp_nv_ny = Jt * W_chol, where W_chol is lower triangular
            blasfeo_dtrmm_rlnn(nv, ny, 1., &s.W_chol, 0, 0, &s.Jt, 0, 0, &s.tmp_nv_ny, 0, 0);
    }

    int N_, nx_, np_;
    bool exact_hessian_;
    std::vector<Stage> stages_;
    std::unique_ptr<CasadiEval> evals_[3][N_SLOTS];
};

/// fatrop's Nlp<OcpType> interface on top of AcadosFatropProblem.
class AcadosNlp : public fatrop::Nlp<OcpType>
{
    typedef ProblemInfo<OcpType> OcpInfo;
    typedef AcadosFatropProblem Problem;

 public:
    explicit AcadosNlp(const std::shared_ptr<Problem>& prob)
        : prob_(prob), ocp_dims_(make_dims(*prob)), nlp_dims_(make_nlp_dims(ocp_dims_))
    {
    }
    const NlpDims& nlp_dims() const override { return nlp_dims_; }
    const ProblemDims<OcpType>& problem_dims() const override { return ocp_dims_; }

    Index eval_lag_hess(const OcpInfo& info, const Scalar objective_scale,
                        const VecRealView& primal_x, const VecRealView& primal_s,
                        const VecRealView& lam, Hessian<OcpType>& hess) override
    {
        const Scalar* xp = primal_x.data();
        const Scalar* lp = lam.data();
        for (Index k = 0; k < info.dims.K; k++)
            prob_->eval_RSQrqt(k, objective_scale, xp + info.offsets_primal_u[k],
                               xp + info.offsets_primal_x[k],
                               k != info.dims.K - 1 ? lp + info.offsets_g_eq_dyn[k] : nullptr,
                               lp + info.offsets_g_eq_path[k], lp + info.offsets_g_eq_slack[k],
                               &hess.RSQrqt[k].mat());
        return 0;
    }
    Index eval_constr_jac(const OcpInfo& info, const VecRealView& primal_x,
                          const VecRealView& primal_s, Jacobian<OcpType>& jac) override
    {
        const Scalar* xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const Scalar* u = xp + info.offsets_primal_u[k];
            const Scalar* x = xp + info.offsets_primal_x[k];
            prob_->eval_Ggt(k, u, x, &jac.Gg_eqt[k].mat(), &jac.Gg_ineqt[k].mat());
            if (k != info.dims.K - 1) prob_->eval_BAbt(k, u, x, &jac.BAbt[k].mat());
        }
        return 0;
    }
    Index eval_constraint_violation(const OcpInfo& info, const VecRealView& primal_x,
                                    const VecRealView& primal_s, VecRealView& res) override
    {
        const Scalar* xp = primal_x.data();
        Scalar* rp = res.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const Scalar* u = xp + info.offsets_primal_u[k];
            const Scalar* x = xp + info.offsets_primal_x[k];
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
    Index eval_objective_gradient(const OcpInfo& info, const Scalar objective_scale,
                                  const VecRealView& primal_x, const VecRealView& primal_s,
                                  VecRealView& grad_x, VecRealView& grad_s) override
    {
        grad_s.block(info.number_of_g_eq_slack, 0) = 0;
        const Scalar* xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
            prob_->eval_rq(k, objective_scale, xp + info.offsets_primal_u[k],
                           xp + info.offsets_primal_x[k], &grad_x.vec(),
                           grad_x.ai() + info.offsets_tangent_u[k]);
        return 0;
    }
    Index eval_objective(const OcpInfo& info, const Scalar objective_scale,
                         const VecRealView& primal_x, const VecRealView& primal_s,
                         Scalar& res) override
    {
        res = 0;
        const Scalar* xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
            res += prob_->eval_L(k, objective_scale, xp + info.offsets_primal_u[k],
                                 xp + info.offsets_primal_x[k]);
        return 0;
    }
    Index get_bounds(const OcpInfo& info, VecRealView& lower_bounds,
                     VecRealView& upper_bounds) override
    {
        if (info.number_of_slack_variables == 0) return 0;
        for (Index k = 0; k < info.dims.K; k++)
            prob_->get_bounds(k, lower_bounds.data() + info.offsets_slack[k],
                              upper_bounds.data() + info.offsets_slack[k]);
        return 0;
    }
    Index get_initial_primal(const OcpInfo& info, VecRealView& primal_x) override
    {
        Scalar* xp = primal_x.data();
        for (Index k = 0; k < info.dims.K; k++)
        {
            const Stage& s = prob_->stage(k);
            std::copy(s.u.begin(), s.u.end(), xp + info.offsets_primal_u[k]);
            std::copy(s.x.begin(), s.x.end(), xp + info.offsets_primal_x[k]);
        }
        return 0;
    }
    void get_primal_damping(const OcpInfo& info, VecRealView& damping) override { damping = 0; }
    void apply_jacobian_s_transpose(const OcpInfo& info, const VecRealView& multipliers,
                                    const Scalar alpha, const VecRealView& y,
                                    VecRealView& out) override
    {
        out = alpha * y;
        out.block(info.number_of_slack_variables, 0) =
            out.block(info.number_of_slack_variables, 0) -
            multipliers.block(info.number_of_slack_variables, info.offset_g_eq_slack);
    }

 private:
    static ProblemDims<OcpType> make_dims(Problem& p)
    {
        const Index K = p.N() + 1;
        std::vector<Index> nu(K), nx(K), ng(K), ng_ineq(K);
        for (Index k = 0; k < K; k++)
        {
            nu[k] = p.stage(k).nu;
            nx[k] = p.stage(k).x.size();
            ng[k] = p.stage(k).neq;
            ng_ineq[k] = p.stage(k).nineq;
        }
        return ProblemDims<OcpType>(K, nu, nx, ng, ng_ineq);
    }
    static NlpDims make_nlp_dims(const ProblemDims<OcpType>& d)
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

/// Solver instance behind the generated C API.
struct Solver
{
    std::shared_ptr<AcadosFatropProblem> prob;
    fatrop::OptionRegistry options;
    std::unique_ptr<fatrop::IpAlgBuilder<OcpType>> builder;
    std::shared_ptr<fatrop::IpAlgorithm<OcpType>> alg;
    std::shared_ptr<fatrop::IpData<OcpType>> data;
    int status = -1;
    double time_total = 0.;
};
}  // namespace acados_fatrop

#endif  // ACADOS_FATROP_NLP_HPP_
