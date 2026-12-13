// Unified SC1 HPC pilot implementation. Operators share one PCG core.
// reduced_copy removes redundant output clearing/copying only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
enum class Variant { Baseline, ReducedCopy };
bool g_all_timed_repeats_pass = true;
const char* variant_name(Variant v) { return v == Variant::Baseline ? "baseline" : "reduced_copy"; }

struct CaseData {
    int n = 0;
    double length = 1.0, epsilon = 0.0, rtol = 0.0, atol = 0.0;
    int maxiter = 0;
    std::string rhs_name;
    std::vector<double> b, probe, u_reference;
};

void read_vector(std::ifstream& in, int size, std::vector<double>& values) {
    values.resize(static_cast<std::size_t>(size));
    for (double& value : values)
        if (!(in >> value)) throw std::runtime_error("unexpected end of vector");
}

CaseData read_case(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open case: " + path);
    std::string magic, key;
    in >> magic;
    if (magic != "SC_CPP_CASE_V1") throw std::runtime_error("unsupported case format");
    CaseData data;
    while (in >> key) {
        if (key == "n") in >> data.n;
        else if (key == "length") in >> data.length;
        else if (key == "epsilon") in >> data.epsilon;
        else if (key == "rtol") in >> data.rtol;
        else if (key == "atol") in >> data.atol;
        else if (key == "maxiter") in >> data.maxiter;
        else if (key == "rhs_name") in >> data.rhs_name;
        else if (key == "b") read_vector(in, data.n * data.n, data.b);
        else if (key == "probe") read_vector(in, data.n * data.n, data.probe);
        else if (key == "u_reference") read_vector(in, data.n * data.n, data.u_reference);
        else if (key == "end") break;
        else throw std::runtime_error("unknown case key: " + key);
    }
    if (data.n <= 0 || data.b.size() != static_cast<std::size_t>(data.n * data.n) ||
        data.probe.size() != data.b.size() || data.u_reference.size() != data.b.size())
        throw std::runtime_error("incomplete case");
    return data;
}

template <class F> double wall_seconds(F&& f) {
    const auto start = Clock::now();
    f();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Metrics {
    bool enabled = false;
    double operator_apply_seconds = 0.0, preconditioner_apply_seconds = 0.0;
    double dot_reduction_seconds = 0.0, vector_update_seconds = 0.0;
    double true_residual_verification_seconds = 0.0;
    long long operator_apply_calls = 0, preconditioner_apply_calls = 0;
    long long dot_reduction_calls = 0, vector_update_calls = 0;
    long long true_residual_verification_calls = 0;
};

struct MatrixFreeOperator {
    int n; double epsilon, h; Variant variant;
    MatrixFreeOperator(const CaseData& d, Variant v)
        : n(d.n), epsilon(d.epsilon), h(d.length / static_cast<double>(d.n + 1)), variant(v) {}
    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        if (variant == Variant::Baseline) output.assign(input.size(), 0.0);
        else output.resize(input.size());
        const double inv_h2 = 1.0 / (h * h), diagonal = 2.0 + 2.0 * epsilon;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < n; ++row) for (int column = 0; column < n; ++column) {
            const int k = row * n + column;
            double value = diagonal * input[k];
            if (column > 0) value -= input[k - 1];
            if (column + 1 < n) value -= input[k + 1];
            if (row > 0) value -= epsilon * input[k - n];
            if (row + 1 < n) value -= epsilon * input[k + n];
            output[k] = inv_h2 * value;
        }
    }
};

struct CsrOperator {
    int n; Variant variant;
    std::vector<int> row_ptr, column_index;
    std::vector<double> values;
    CsrOperator(const CaseData& d, Variant v) : n(d.n), variant(v) {
        const int size = n * n;
        const double h = d.length / static_cast<double>(n + 1), inv_h2 = 1.0 / (h * h);
        const double diagonal = (2.0 + 2.0 * d.epsilon) * inv_h2;
        row_ptr.reserve(static_cast<std::size_t>(size) + 1); row_ptr.push_back(0);
        for (int row = 0; row < n; ++row) for (int column = 0; column < n; ++column) {
            if (column > 0) { column_index.push_back(row*n+column-1); values.push_back(-inv_h2); }
            column_index.push_back(row*n+column); values.push_back(diagonal);
            if (column + 1 < n) { column_index.push_back(row*n+column+1); values.push_back(-inv_h2); }
            if (row > 0) { column_index.push_back((row-1)*n+column); values.push_back(-d.epsilon*inv_h2); }
            if (row + 1 < n) { column_index.push_back((row+1)*n+column); values.push_back(-d.epsilon*inv_h2); }
            row_ptr.push_back(static_cast<int>(values.size()));
        }
    }
    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        if (variant == Variant::Baseline) output.assign(input.size(), 0.0);
        else output.resize(input.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < n*n; ++row) {
            double result = 0.0;
            for (int p = row_ptr[row]; p < row_ptr[row+1]; ++p) result += values[p] * input[column_index[p]];
            output[row] = result;
        }
    }
};

struct IdentityPreconditioner {
    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output.resize(input.size()); std::copy(input.begin(), input.end(), output.begin());
    }
};
struct JacobiPreconditioner {
    double inverse_diagonal;
    explicit JacobiPreconditioner(const CaseData& d) {
        const double h = d.length / static_cast<double>(d.n + 1);
        inverse_diagonal = h*h / (2.0 + 2.0*d.epsilon);
    }
    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output.resize(input.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long k = 0; k < static_cast<long long>(input.size()); ++k) output[static_cast<std::size_t>(k)] = inverse_diagonal * input[static_cast<std::size_t>(k)];
    }
};

struct LinePreconditioner {
    int n; double off; Variant variant;
    std::vector<double> inverse_pivot, upper_prime;
    LinePreconditioner(const CaseData& d, Variant v) : n(d.n), variant(v) {
        const double h = d.length / static_cast<double>(n + 1), inv_h2 = 1.0/(h*h);
        const double diagonal = (2.0 + 2.0*d.epsilon)*inv_h2; off = -inv_h2;
        inverse_pivot.resize(n); upper_prime.resize(std::max(0, n-1));
        inverse_pivot[0] = 1.0/diagonal;
        if (n > 1) upper_prime[0] = off*inverse_pivot[0];
        for (int column=1; column<n; ++column) {
            const double denominator = diagonal - off*upper_prime[column-1];
            inverse_pivot[column] = 1.0/denominator;
            if (column+1<n) upper_prime[column] = off*inverse_pivot[column];
        }
    }
    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output.resize(input.size());
        if (variant == Variant::Baseline) std::copy(input.begin(), input.end(), output.begin());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int row=0; row<n; ++row) {
            const int start=row*n;
            if (variant == Variant::ReducedCopy) {
                output[start] = input[start]*inverse_pivot[0];
                for (int column=1; column<n; ++column) {
                    const int k=start+column;
                    output[k]=(input[k]-off*output[k-1])*inverse_pivot[column];
                }
            } else {
                output[start] *= inverse_pivot[0];
                for (int column=1; column<n; ++column) {
                    const int k=start+column;
                    output[k]=(output[k]-off*output[k-1])*inverse_pivot[column];
                }
            }
            for (int column=n-2; column>=0; --column) {
                const int k=start+column; output[k] -= upper_prime[column]*output[k+1];
            }
        }
    }
};

template <class Operator> double dot_product(const std::vector<double>& a, const std::vector<double>& b, Metrics* m) {
    double result=0.0;
    auto work=[&]() {
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : result)
#endif
        for (long long k=0; k<static_cast<long long>(a.size()); ++k) result += a[static_cast<std::size_t>(k)]*b[static_cast<std::size_t>(k)];
    };
    if (m && m->enabled) { const double s=wall_seconds(work); m->dot_reduction_seconds+=s; ++m->dot_reduction_calls; }
    else work();
    return result;
}
template <class Operator> void apply_operator(const Operator& op, const std::vector<double>& in, std::vector<double>& out, Metrics* m) {
    if (m && m->enabled) { const double s=wall_seconds([&](){op.apply(in,out);}); m->operator_apply_seconds+=s; ++m->operator_apply_calls; }
    else op.apply(in,out);
}
template <class Preconditioner> void apply_preconditioner(const Preconditioner& p, const std::vector<double>& in, std::vector<double>& out, Metrics* m) {
    if (m && m->enabled) { const double s=wall_seconds([&](){p.apply(in,out);}); m->preconditioner_apply_seconds+=s; ++m->preconditioner_apply_calls; }
    else p.apply(in,out);
}
void vector_update(std::vector<double>& left, const std::vector<double>& right, double alpha, bool subtract, Metrics* m) {
    auto work=[&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long k=0; k<static_cast<long long>(left.size()); ++k) {
            const std::size_t i=static_cast<std::size_t>(k);
            if (subtract) left[i]-=alpha*right[i]; else left[i]+=alpha*right[i];
        }
    };
    if (m && m->enabled) { const double s=wall_seconds(work); m->vector_update_seconds+=s; ++m->vector_update_calls; }
    else work();
}

struct SolverWorkspace {
    std::vector<double> solution, residual, z, p, ap, ax, true_residual, gap;
    explicit SolverWorkspace(std::size_t size)
        : solution(size), residual(size), z(size), p(size), ap(size), ax(size),
          true_residual(size), gap(size) {}
    void reset(const std::vector<double>& b) { std::fill(solution.begin(), solution.end(), 0.0); std::copy(b.begin(), b.end(), residual.begin()); }
};
struct ResidualRecord {
    int iteration = 0;
    double recursive_norm = std::numeric_limits<double>::quiet_NaN();
    double recursive_relative_residual = std::numeric_limits<double>::quiet_NaN();
    double true_norm = std::numeric_limits<double>::quiet_NaN();
    double true_relative_residual = std::numeric_limits<double>::quiet_NaN();
    double gap_norm = std::numeric_limits<double>::quiet_NaN();
    double relative_gap = std::numeric_limits<double>::quiet_NaN();
    double stopping_threshold_l2 = std::numeric_limits<double>::quiet_NaN();
    bool true_residual_checked = false, candidate = false, candidate_accepted = false;
};
struct SolverResult {
    int iterations=0; bool converged=false, true_residual_satisfies=false;
    double true_relative_residual=std::numeric_limits<double>::quiet_NaN(), stopping_threshold_l2=0.0;
    double final_recursive_relative_residual=std::numeric_limits<double>::quiet_NaN();
    int candidate_check_count=0, rejected_candidate_count=0, first_candidate_iteration=-1;
    int accepted_iteration=-1, additional_iterations_after_first_candidate=0;
    int true_residual_verification_count=0;
    std::string termination_reason="not_started", stopping_protocol_version="V2_candidate_true_residual";
    std::vector<ResidualRecord> residual_history;
    int requested_threads=1, actual_team_size=1;
    std::vector<double> solution; Metrics metrics;
};

int requested_thread_count() {
    const char* value = std::getenv("OMP_NUM_THREADS");
    if (value == nullptr || *value == '\0') return 1;
    try { return std::max(1, std::stoi(value)); }
    catch (...) { return -1; }
}

int actual_openmp_team_size() {
#ifdef _OPENMP
    int team_size = 1;
#pragma omp parallel
    {
#pragma omp single
        team_size = omp_get_num_threads();
    }
    return team_size;
#else
    return 1;
#endif
}

template <class Operator>
ResidualRecord verify_true_residual(const Operator& op, const CaseData& d,
                                    SolverWorkspace& w, Metrics* m, int iteration,
                                    double recursive_norm, double bnorm,
                                    double threshold, bool candidate) {
    ResidualRecord check;
    check.iteration = iteration;
    check.recursive_norm = recursive_norm;
    check.recursive_relative_residual = bnorm == 0.0
        ? (recursive_norm == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN())
        : recursive_norm / bnorm;
    check.stopping_threshold_l2 = threshold;
    check.candidate = candidate;
    auto work = [&]() {
        op.apply(w.solution, w.ax);
        for (std::size_t i = 0; i < w.true_residual.size(); ++i) {
            w.true_residual[i] = d.b[i] - w.ax[i];
            w.gap[i] = w.true_residual[i] - w.residual[i];
        }
        check.true_norm = std::sqrt(dot_product<Operator>(w.true_residual, w.true_residual, nullptr));
        check.gap_norm = std::sqrt(dot_product<Operator>(w.gap, w.gap, nullptr));
        check.true_relative_residual = bnorm == 0.0
            ? (check.true_norm == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN())
            : check.true_norm / bnorm;
        check.relative_gap = bnorm == 0.0
            ? (check.gap_norm == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN())
            : check.gap_norm / bnorm;
    };
    if (m && m->enabled) {
        const double seconds = wall_seconds(work);
        m->true_residual_verification_seconds += seconds;
        ++m->true_residual_verification_calls;
    } else {
        work();
    }
    check.true_residual_checked = true;
    check.candidate_accepted = std::isfinite(check.true_norm) && check.true_norm <= threshold;
    return check;
}

std::string json_number(double value) {
    if (!std::isfinite(value)) return "null";
    std::ostringstream out; out << std::setprecision(17) << value; return out.str();
}

std::string residual_record_json(const ResidualRecord& c) {
    std::ostringstream out;
    out << "{\"iteration\":" << c.iteration
        << ",\"recursive_norm\":" << json_number(c.recursive_norm)
        << ",\"recursive_relative_residual\":" << json_number(c.recursive_relative_residual)
        << ",\"true_residual_norm\":" << json_number(c.true_norm)
        << ",\"true_relative_residual\":" << json_number(c.true_relative_residual)
        << ",\"gap_norm\":" << json_number(c.gap_norm)
        << ",\"relative_gap\":" << json_number(c.relative_gap)
        << ",\"stopping_threshold_l2\":" << json_number(c.stopping_threshold_l2)
        << ",\"true_residual_checked\":" << (c.true_residual_checked ? "true" : "false")
        << ",\"candidate\":" << (c.candidate ? "true" : "false")
        << ",\"candidate_accepted\":" << (c.candidate_accepted ? "true" : "false")
        << "}";
    return out.str();
}

template <class Operator, class Preconditioner>
SolverResult solve_pcg(const Operator& op, const CaseData& d, const Preconditioner& p,
                       SolverWorkspace& w, Metrics* m, bool keep_solution,
                       bool diagnostic, int diagnostic_interval) {
    SolverResult result; w.reset(d.b);
    const double bnorm = std::sqrt(dot_product<Operator>(d.b, d.b, m));
    const double threshold = std::max(d.atol, d.rtol * bnorm);
    result.stopping_threshold_l2 = threshold;
    auto save_history = [&](const ResidualRecord& check) {
        if (diagnostic) result.residual_history.push_back(check);
    };
    double current_recursive_norm = bnorm;
    result.final_recursive_relative_residual = bnorm == 0.0 ? 0.0 : 1.0;

    if (!std::isfinite(bnorm) || !std::isfinite(threshold)) {
        result.termination_reason = "nonfinite_rhs_norm";
    } else if (bnorm <= threshold) {
        ++result.candidate_check_count;
        result.first_candidate_iteration = 0;
        ResidualRecord check = verify_true_residual(op, d, w, m, 0, bnorm, bnorm, threshold, true);
        ++result.true_residual_verification_count;
        save_history(check);
        result.true_relative_residual = check.true_relative_residual;
        result.true_residual_satisfies = check.candidate_accepted;
        if (check.candidate_accepted) {
            result.converged = true;
            result.accepted_iteration = 0;
            result.termination_reason = "initial_residual_converged";
        } else {
            ++result.rejected_candidate_count;
            result.termination_reason = "initial_candidate_rejected";
        }
    } else {
        apply_preconditioner(p, w.residual, w.z, m); w.p = w.z;
        double rho = dot_product<Operator>(w.residual, w.z, m);
        int last_verified_iteration = -1;
        ResidualRecord last_check;
        for (int iteration = 1; iteration <= d.maxiter; ++iteration) {
            apply_operator(op, w.p, w.ap, m);
            const double denominator = dot_product<Operator>(w.p, w.ap, m);
            if (!(denominator > 0.0) || !std::isfinite(denominator)) {
                result.termination_reason = "denominator_breakdown";
                break;
            }
            const double alpha = rho / denominator;
            vector_update(w.solution, w.p, alpha, false, m);
            vector_update(w.residual, w.ap, alpha, true, m);
            const double rn = std::sqrt(dot_product<Operator>(w.residual, w.residual, m));
            result.iterations = iteration;
            current_recursive_norm = rn;
            result.final_recursive_relative_residual = bnorm == 0.0
                ? (rn == 0.0 ? 0.0 : std::numeric_limits<double>::quiet_NaN())
                : rn / bnorm;
            if (!std::isfinite(rn)) {
                result.termination_reason = "nonfinite_recursive_residual";
                ResidualRecord record;
                record.iteration = iteration; record.recursive_norm = rn;
                record.recursive_relative_residual = result.final_recursive_relative_residual;
                record.stopping_threshold_l2 = threshold;
                save_history(record);
                break;
            }

            const bool candidate = rn <= threshold;
            const bool scheduled_check = diagnostic && diagnostic_interval > 0 &&
                (iteration % diagnostic_interval == 0);
            ResidualRecord record;
            record.iteration = iteration;
            record.recursive_norm = rn;
            record.recursive_relative_residual = result.final_recursive_relative_residual;
            record.stopping_threshold_l2 = threshold;
            record.candidate = candidate;
            if (candidate || scheduled_check) {
                if (candidate) {
                    ++result.candidate_check_count;
                    if (result.first_candidate_iteration < 0) result.first_candidate_iteration = iteration;
                }
                ResidualRecord check = verify_true_residual(op, d, w, m, iteration, rn, bnorm, threshold, candidate);
                ++result.true_residual_verification_count;
                last_verified_iteration = iteration;
                last_check = check;
                record = check;
                if (candidate) {
                    result.true_residual_satisfies = check.candidate_accepted;
                    result.true_relative_residual = check.true_relative_residual;
                    if (check.candidate_accepted) {
                        result.converged = true;
                        result.accepted_iteration = iteration;
                        result.termination_reason = "candidate_true_residual_accepted";
                        save_history(record);
                        break;
                    }
                    ++result.rejected_candidate_count;
                }
            }
            save_history(record);

            apply_preconditioner(p, w.residual, w.z, m);
            const double next_rho = dot_product<Operator>(w.residual, w.z, m);
            if (!std::isfinite(next_rho) || rho == 0.0) {
                result.termination_reason = "rho_breakdown";
                break;
            }
            const double beta = next_rho / rho;
            auto search = [&]() {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (long long k = 0; k < static_cast<long long>(w.p.size()); ++k) {
                    const std::size_t i = static_cast<std::size_t>(k);
                    w.p[i] = w.z[i] + beta * w.p[i];
                }
            };
            if (m && m->enabled) {
                const double s = wall_seconds(search);
                m->vector_update_seconds += s; ++m->vector_update_calls;
            } else search();
            rho = next_rho;
        }
        if (result.termination_reason == "not_started") result.termination_reason = "maxiter_reached";
        if (result.first_candidate_iteration >= 0) {
            const int endpoint = result.accepted_iteration >= 0 ? result.accepted_iteration : result.iterations;
            result.additional_iterations_after_first_candidate = endpoint - result.first_candidate_iteration;
        }

        const bool can_reuse_last = last_verified_iteration == result.iterations && last_verified_iteration >= 0;
        ResidualRecord final_check;
        if (can_reuse_last) {
            final_check = last_check;
        } else {
            final_check = verify_true_residual(op, d, w, m, result.iterations,
                                               current_recursive_norm, bnorm, threshold, false);
            ++result.true_residual_verification_count;
        }
        result.true_relative_residual = final_check.true_relative_residual;
        result.true_residual_satisfies = std::isfinite(final_check.true_norm) && final_check.true_norm <= threshold;
        if (result.accepted_iteration < 0) result.converged = false;
        result.converged = result.converged && result.true_residual_satisfies;
        if (diagnostic && (!can_reuse_last || final_check.iteration != last_verified_iteration)) save_history(final_check);
    }
    if (result.termination_reason == "not_started") result.termination_reason = "maxiter_reached";
    if (keep_solution) result.solution = w.solution;
    if (m) result.metrics = *m;
    return result;
}

template <class T> std::string vector_json(const std::vector<T>& values) {
    std::ostringstream out; out<<"[";
    for (std::size_t i=0;i<values.size();++i) { if(i) out<<","; out<<std::setprecision(17)<<values[i]; }
    return out.str()+"]";
}
std::string metrics_json(const Metrics& m) {
    std::ostringstream out;
    out<<"{\"enabled\":"<<(m.enabled?"true":"false")<<",\"operator_apply_seconds\":"<<std::setprecision(17)<<m.operator_apply_seconds
       <<",\"preconditioner_apply_seconds\":"<<m.preconditioner_apply_seconds<<",\"dot_reduction_seconds\":"<<m.dot_reduction_seconds
       <<",\"vector_update_seconds\":"<<m.vector_update_seconds<<",\"true_residual_verification_seconds\":"<<m.true_residual_verification_seconds
       <<",\"operator_apply_calls\":"<<m.operator_apply_calls
       <<",\"preconditioner_apply_calls\":"<<m.preconditioner_apply_calls<<",\"dot_reduction_calls\":"<<m.dot_reduction_calls
       <<",\"vector_update_calls\":"<<m.vector_update_calls<<",\"true_residual_verification_calls\":"<<m.true_residual_verification_calls<<"}"; return out.str();
}
std::string result_json(const SolverResult& r, bool include_solution, bool include_history) {
    std::ostringstream out;
    out<<"{\"iterations\":"<<r.iterations<<",\"converged\":"<<(r.converged?"true":"false")
       <<",\"true_residual_satisfies\":"<<(r.true_residual_satisfies?"true":"false")<<",\"true_relative_residual\":"<<json_number(r.true_relative_residual)
       <<",\"stopping_threshold_l2\":"<<json_number(r.stopping_threshold_l2)
       <<",\"candidate_check_count\":"<<r.candidate_check_count
       <<",\"rejected_candidate_count\":"<<r.rejected_candidate_count
       <<",\"first_candidate_iteration\":"<<r.first_candidate_iteration
       <<",\"accepted_iteration\":"<<r.accepted_iteration
       <<",\"additional_iterations_after_first_candidate\":"<<r.additional_iterations_after_first_candidate
       <<",\"final_recursive_relative_residual\":"<<json_number(r.final_recursive_relative_residual)
       <<",\"final_true_relative_residual\":"<<json_number(r.true_relative_residual)
       <<",\"true_residual_verification_count\":"<<r.true_residual_verification_count
       <<",\"termination_reason\":\""<<r.termination_reason<<"\""
       <<",\"stopping_protocol_version\":\""<<r.stopping_protocol_version<<"\""
       <<",\"requested_threads\":"<<r.requested_threads
       <<",\"actual_team_size\":"<<r.actual_team_size
       <<",\"metrics\":"<<metrics_json(r.metrics);
    if(include_solution) out<<",\"solution\":"<<vector_json(r.solution);
    if(include_history) {
        out<<",\"residual_history\":[";
        for(std::size_t i=0;i<r.residual_history.size();++i) { if(i) out<<","; out<<residual_record_json(r.residual_history[i]); }
        out<<"]";
    }
    return out.str()+"}";
}

template <class Operator, class Preconditioner>
std::string benchmark_solver(const Operator& op,const CaseData& d,Preconditioner& p,SolverWorkspace& w,const std::string& name,double op_setup,double p_setup,double w_setup,int warmup,int repeats,bool profile,bool include_solution,bool diagnostic,int diagnostic_interval) {
    if(repeats<=0) throw std::runtime_error("repeats must be positive");
    for(int i=0;i<warmup;++i) { Metrics m; m.enabled=profile; (void)solve_pcg(op,d,p,w,profile?&m:nullptr,false,diagnostic,diagnostic_interval); }
    std::vector<double> times; std::vector<std::string> payloads; std::vector<SolverResult> results;
    const int requested_threads = requested_thread_count();
    std::vector<double> totals;
    for(int i=0;i<repeats;++i) {
        Metrics m; m.enabled=profile; SolverResult r;
        r.requested_threads = requested_threads;
        r.actual_team_size = actual_openmp_team_size();
        const double s=wall_seconds([&](){r=solve_pcg(op,d,p,w,profile?&m:nullptr,include_solution,diagnostic,diagnostic_interval);});
        r.requested_threads = requested_threads;
        r.actual_team_size = actual_openmp_team_size();
        r.metrics=m;
        const double total = op_setup + p_setup + w_setup + s;
        times.push_back(s); totals.push_back(total);
        payloads.push_back(result_json(r,include_solution,diagnostic)); results.push_back(std::move(r));
    }
    std::vector<double> sorted=times; std::sort(sorted.begin(),sorted.end()); const double median=sorted[sorted.size()/2];
    std::vector<double> sorted_totals=totals; std::sort(sorted_totals.begin(),sorted_totals.end());
    const double median_total=sorted_totals[sorted_totals.size()/2];
    double mean=0.0; for(double value:times) mean+=value; mean/=static_cast<double>(times.size()); double variance=0.0; for(double value:times) variance+=(value-mean)*(value-mean); variance/=static_cast<double>(times.size());
    bool all_pass=true; for(const SolverResult& r:results) all_pass=all_pass&&r.converged&&r.true_residual_satisfies;
    g_all_timed_repeats_pass = g_all_timed_repeats_pass && all_pass;
    std::ostringstream out;
    out<<"{\"solver\":\""<<name<<"\",\"operator_setup_seconds\":"<<std::setprecision(17)<<op_setup<<",\"preconditioner_setup_seconds\":"<<p_setup<<",\"workspace_setup_seconds\":"<<w_setup
       <<",\"timing_scope\":\"solve includes workspace reset, iterations and final true residual verification; excludes input/output and setup; total includes operator, preconditioner and workspace setup\",\"repeat_times_seconds\":"<<vector_json(times)
       <<",\"repeat_total_with_setup_seconds\":"<<vector_json(totals)
       <<",\"median_solve_seconds\":"<<median<<",\"population_std_solve_seconds\":"<<std::sqrt(variance)<<",\"median_total_with_setup_seconds\":"<<median_total
       <<",\"median_total_with_operator_seconds\":"<<op_setup+p_setup+w_setup+median
       <<",\"all_timed_repeats_pass\":"<<(all_pass?"true":"false")<<",\"timed_results\":[";
    for(std::size_t i=0;i<payloads.size();++i) { if(i) out<<","; out<<"{\"repeat_index\":"<<i<<",\"time_seconds\":"<<times[i]<<",\"result\":"<<payloads[i]<<"}"; }
    out<<"]"; if(!payloads.empty()) out<<",\"representative\":"<<payloads.back(); return out.str()+"}";
}

template <class Operator> std::string run_solver(const Operator& op,const CaseData& d,Variant v,const std::string& name,double op_setup,int warmup,int repeats,bool profile,bool include_solution,bool diagnostic,int diagnostic_interval) {
    const auto workspace_start=Clock::now(); SolverWorkspace w(d.b.size()); const double w_setup=std::chrono::duration<double>(Clock::now()-workspace_start).count();
    if(name=="cg") { IdentityPreconditioner p; return benchmark_solver(op,d,p,w,name,op_setup,0.0,w_setup,warmup,repeats,profile,include_solution,diagnostic,diagnostic_interval); }
    if(name=="jacobi_pcg") { const auto start=Clock::now(); JacobiPreconditioner p(d); const double setup=std::chrono::duration<double>(Clock::now()-start).count(); return benchmark_solver(op,d,p,w,name,op_setup,setup,w_setup,warmup,repeats,profile,include_solution,diagnostic,diagnostic_interval); }
    if(name=="line_pcg") { const auto start=Clock::now(); LinePreconditioner p(d,v); const double setup=std::chrono::duration<double>(Clock::now()-start).count(); return benchmark_solver(op,d,p,w,name,op_setup,setup,w_setup,warmup,repeats,profile,include_solution,diagnostic,diagnostic_interval); }
    throw std::runtime_error("unknown solver: "+name);
}

int main(int argc,char** argv) {
    if(argc<7) { std::cerr<<"usage: hpc_unified CASE OUTPUT --representation matrix_free|csr --solver all|cg|jacobi_pcg|line_pcg [--variant baseline|reduced_copy] [--warmup N] [--repeats N] [--profile 0|1] [--diagnostic --diagnostic-interval N] [--include-actions] [--include-solution]\n"; return 2; }
    try {
#ifdef _OPENMP
        omp_set_dynamic(0);
#endif
        std::string representation, solver="all"; Variant variant=Variant::Baseline; int warmup=0,repeats=1,diagnostic_interval=0; bool profile=false,diagnostic=false,include_actions=false,include_solution=false;
        for(int i=3;i<argc;++i) { const std::string a=argv[i]; if(a=="--representation") representation=argv[++i]; else if(a=="--solver") solver=argv[++i]; else if(a=="--variant") { const std::string x=argv[++i]; if(x=="baseline")variant=Variant::Baseline; else if(x=="reduced_copy")variant=Variant::ReducedCopy; else throw std::runtime_error("bad variant"); } else if(a=="--warmup")warmup=std::stoi(argv[++i]); else if(a=="--repeats")repeats=std::stoi(argv[++i]); else if(a=="--profile")profile=std::stoi(argv[++i])!=0; else if(a=="--diagnostic")diagnostic=true; else if(a=="--diagnostic-interval")diagnostic_interval=std::stoi(argv[++i]); else if(a=="--include-actions")include_actions=true; else if(a=="--include-solution")include_solution=true; else throw std::runtime_error("unknown argument: "+a); }
        if(representation!="matrix_free"&&representation!="csr") throw std::runtime_error("bad representation");
        const CaseData d=read_case(argv[1]); std::unique_ptr<MatrixFreeOperator> mf; std::unique_ptr<CsrOperator> csr; double op_setup=0.0;
        if(representation=="matrix_free"||include_actions) { const auto s=Clock::now(); mf=std::make_unique<MatrixFreeOperator>(d,variant); const double e=std::chrono::duration<double>(Clock::now()-s).count(); if(representation=="matrix_free")op_setup=e; }
        if(representation=="csr"||include_actions) { const auto s=Clock::now(); csr=std::make_unique<CsrOperator>(d,variant); const double e=std::chrono::duration<double>(Clock::now()-s).count(); if(representation=="csr")op_setup=e; }
        std::vector<std::string> solvers; if(solver=="all")solvers={"cg","jacobi_pcg","line_pcg"}; else solvers={solver};
        std::ostringstream output; output<<"{\"status\":\"sc1_hpc_formal_v2\",\"case\":\""<<argv[1]<<"\",\"n\":"<<d.n<<",\"epsilon\":"<<std::setprecision(17)<<d.epsilon<<",\"rhs_name\":\""<<d.rhs_name<<"\",\"representation\":\""<<representation<<"\",\"variant\":\""<<variant_name(variant)<<"\",\"dof_order\":\"row-major k=row*n+column\",\"protocol_version\":\"V2_candidate_true_residual\",\"diagnostic\":"<<(diagnostic?"true":"false")<<",\"diagnostic_interval\":"<<diagnostic_interval<<",\"operator_setup_seconds\":"<<json_number(op_setup)<<",\"requested_threads\":"<<requested_thread_count()<<",\"dynamic_threads_disabled\":true,\"timing_scope\":\"solve includes workspace reset, iterations, candidate true-residual verification and final true residual verification; excludes input/output and setup; total includes operator, preconditioner and workspace setup\",\"solvers\":{";
        for(std::size_t i=0;i<solvers.size();++i) { if(i)output<<","; const std::string& name=solvers[i]; const std::string payload=representation=="csr"?run_solver(*csr,d,variant,name,op_setup,warmup,repeats,profile,include_solution,diagnostic,diagnostic_interval):run_solver(*mf,d,variant,name,op_setup,warmup,repeats,profile,include_solution,diagnostic,diagnostic_interval); output<<"\""<<name<<"\":"<<payload; }
        output<<"}";
        if(include_actions) { std::vector<double> ma,ca,ja,la; mf->apply(d.probe,ma); csr->apply(d.probe,ca); JacobiPreconditioner jp(d); LinePreconditioner lp(d,variant); jp.apply(d.probe,ja); lp.apply(d.probe,la); output<<",\"actions\":{\"matrix_free\":"<<vector_json(ma)<<",\"csr\":"<<vector_json(ca)<<",\"jacobi\":"<<vector_json(ja)<<",\"line\":"<<vector_json(la)<<"}"; }
        output<<"}\n"; std::ofstream out(argv[2]); if(!out)throw std::runtime_error("cannot write output"); out<<output.str();
    } catch(const std::exception& error) { std::cerr<<"error: "<<error.what()<<"\n"; return 1; }
    return g_all_timed_repeats_pass ? 0 : 1;
}
