// Serial matrix-free port of the anisotropic diffusion validation prototype.
// First representation choice: matrix-free five-point stencil, not CSR.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct CaseData {
    int n = 0;
    double length = 1.0;
    double epsilon = 0.0;
    double rtol = 0.0;
    double atol = 0.0;
    int maxiter = 0;
    std::string rhs_name;
    std::vector<double> b;
    std::vector<double> probe;
    std::vector<double> u_reference;
};

void read_vector(std::ifstream& input, int size, std::vector<double>& values) {
    values.resize(static_cast<std::size_t>(size));
    for (double& value : values) {
        if (!(input >> value)) {
            throw std::runtime_error("unexpected end of vector in case file");
        }
    }
}

CaseData read_case(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open case file: " + path);
    }
    std::string magic;
    input >> magic;
    if (magic != "SC_CPP_CASE_V1") {
        throw std::runtime_error("unsupported case file format");
    }
    CaseData data;
    std::string key;
    while (input >> key) {
        if (key == "n") {
            input >> data.n;
        } else if (key == "length") {
            input >> data.length;
        } else if (key == "epsilon") {
            input >> data.epsilon;
        } else if (key == "rtol") {
            input >> data.rtol;
        } else if (key == "atol") {
            input >> data.atol;
        } else if (key == "maxiter") {
            input >> data.maxiter;
        } else if (key == "rhs_name") {
            input >> data.rhs_name;
        } else if (key == "b") {
            read_vector(input, data.n * data.n, data.b);
        } else if (key == "probe") {
            read_vector(input, data.n * data.n, data.probe);
        } else if (key == "u_reference") {
            read_vector(input, data.n * data.n, data.u_reference);
        } else if (key == "end") {
            break;
        } else {
            throw std::runtime_error("unknown case key: " + key);
        }
    }
    if (data.n <= 0 || data.b.size() != static_cast<std::size_t>(data.n * data.n) ||
        data.probe.size() != data.b.size() || data.u_reference.size() != data.b.size()) {
        throw std::runtime_error("incomplete case data");
    }
    return data;
}

double squared_norm(const std::vector<double>& vector) {
    double result = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : result)
#endif
    for (long long index = 0; index < static_cast<long long>(vector.size()); ++index) {
        result += vector[static_cast<std::size_t>(index)] * vector[static_cast<std::size_t>(index)];
    }
    return result;
}

double dot_product(const std::vector<double>& left, const std::vector<double>& right) {
    double result = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : result)
#endif
    for (long long index = 0; index < static_cast<long long>(left.size()); ++index) {
        const std::size_t i = static_cast<std::size_t>(index);
        result += left[i] * right[i];
    }
    return result;
}

class MatrixFreeOperator {
public:
    explicit MatrixFreeOperator(const CaseData& data)
        : n_(data.n), epsilon_(data.epsilon), h_(data.length / static_cast<double>(data.n + 1)) {}

    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output.assign(input.size(), 0.0);
        const double inverse_h_squared = 1.0 / (h_ * h_);
        const double diagonal = 2.0 + 2.0 * epsilon_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < n_; ++row) {
            for (int column = 0; column < n_; ++column) {
                const int index = row * n_ + column;
                double value = diagonal * input[index];
                if (column > 0) value -= input[index - 1];
                if (column + 1 < n_) value -= input[index + 1];
                if (row > 0) value -= epsilon_ * input[index - n_];
                if (row + 1 < n_) value -= epsilon_ * input[index + n_];
                output[index] = inverse_h_squared * value;
            }
        }
    }

    int size() const { return n_ * n_; }

private:
    int n_;
    double epsilon_;
    double h_;
};

class JacobiPreconditioner {
public:
    explicit JacobiPreconditioner(const CaseData& data)
        : inverse_diagonal((data.length / static_cast<double>(data.n + 1)) *
                           (data.length / static_cast<double>(data.n + 1)) /
                           (2.0 + 2.0 * data.epsilon)) {}

    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output.resize(input.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long index = 0; index < static_cast<long long>(input.size()); ++index) {
            const std::size_t i = static_cast<std::size_t>(index);
            output[i] = inverse_diagonal * input[i];
        }
    }

private:
    double inverse_diagonal;
};

class LinePreconditioner {
public:
    explicit LinePreconditioner(const CaseData& data)
        : n_(data.n), h_(data.length / static_cast<double>(data.n + 1)) {
        const double inverse_h_squared = 1.0 / (h_ * h_);
        const double diagonal = (2.0 + 2.0 * data.epsilon) * inverse_h_squared;
        const double off_diagonal = -inverse_h_squared;
        inverse_pivot.resize(n_);
        upper_prime.resize(std::max(0, n_ - 1));
        inverse_pivot[0] = 1.0 / diagonal;
        if (n_ > 1) upper_prime[0] = off_diagonal * inverse_pivot[0];
        for (int column = 1; column < n_; ++column) {
            const double denominator = diagonal - off_diagonal * upper_prime[column - 1];
            inverse_pivot[column] = 1.0 / denominator;
            if (column + 1 < n_) upper_prime[column] = off_diagonal * inverse_pivot[column];
        }
        off_ = off_diagonal;
    }

    void apply(const std::vector<double>& input, std::vector<double>& output) const {
        output = input;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int row = 0; row < n_; ++row) {
            const int start = row * n_;
            output[start] *= inverse_pivot[0];
            for (int column = 1; column < n_; ++column) {
                const int index = start + column;
                output[index] = (output[index] - off_ * output[index - 1]) * inverse_pivot[column];
            }
            for (int column = n_ - 2; column >= 0; --column) {
                const int index = start + column;
                output[index] -= upper_prime[column] * output[index + 1];
            }
        }
    }

private:
    int n_;
    double h_;
    double off_;
    std::vector<double> inverse_pivot;
    std::vector<double> upper_prime;
};

enum class PreconditionerKind { None, Jacobi, Line };

struct SolverResult {
    std::vector<double> solution;
    int iterations = 0;
    bool converged = false;
    double recurrent_relative_residual = 0.0;
    double true_relative_residual = 0.0;
    double stopping_threshold = 0.0;
};

void apply_preconditioner(
    PreconditionerKind kind,
    const std::vector<double>& input,
    std::vector<double>& output,
    const JacobiPreconditioner& jacobi,
    const LinePreconditioner& line) {
    if (kind == PreconditionerKind::None) {
        output = input;
    } else if (kind == PreconditionerKind::Jacobi) {
        jacobi.apply(input, output);
    } else {
        line.apply(input, output);
    }
}

SolverResult solve_pcg(
    const MatrixFreeOperator& matrix,
    const std::vector<double>& b,
    double rtol,
    double atol,
    int maxiter,
    PreconditionerKind kind,
    const JacobiPreconditioner& jacobi,
    const LinePreconditioner& line) {
    const double b_norm = std::sqrt(squared_norm(b));
    const double threshold = std::max(atol, rtol * b_norm);
    SolverResult result;
    result.solution.assign(b.size(), 0.0);
    std::vector<double> r = b;
    std::vector<double> z;
    std::vector<double> p;
    std::vector<double> ap;
    apply_preconditioner(kind, r, z, jacobi, line);
    p = z;
    double rho = dot_product(r, z);
    double recurrent_norm = std::sqrt(squared_norm(r));
    for (int iteration = 1; iteration <= maxiter; ++iteration) {
        matrix.apply(p, ap);
        const double denominator = dot_product(p, ap);
        if (!(denominator > 0.0) || !std::isfinite(denominator)) break;
        const double alpha = rho / denominator;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t i = 0; i < result.solution.size(); ++i) {
            result.solution[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        recurrent_norm = std::sqrt(squared_norm(r));
        result.iterations = iteration;
        if (recurrent_norm <= threshold) {
            result.converged = true;
            break;
        }
        apply_preconditioner(kind, r, z, jacobi, line);
        const double next_rho = dot_product(r, z);
        if (!std::isfinite(next_rho) || rho == 0.0) break;
        const double beta = next_rho / rho;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = z[i] + beta * p[i];
        rho = next_rho;
    }
    std::vector<double> true_residual;
    std::vector<double> ax;
    matrix.apply(result.solution, ax);
    true_residual.resize(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) true_residual[i] = b[i] - ax[i];
    result.recurrent_relative_residual = b_norm == 0.0 ? 0.0 : recurrent_norm / b_norm;
    result.true_relative_residual = b_norm == 0.0 ? 0.0 : std::sqrt(squared_norm(true_residual)) / b_norm;
    result.stopping_threshold = threshold;
    if (result.true_relative_residual > (b_norm == 0.0 ? 0.0 : threshold / b_norm)) result.converged = false;
    return result;
}

void write_vector(std::ofstream& output, const std::string& name, const std::vector<double>& values) {
    output << name;
    for (double value : values) output << " " << std::setprecision(17) << value;
    output << "\n";
}

void write_solver(std::ofstream& output, const std::string& name, const SolverResult& result) {
    output << "solver " << name << "\n";
    output << "iterations " << result.iterations << "\n";
    output << "converged " << (result.converged ? 1 : 0) << "\n";
    output << "recurrent_relative_residual " << std::setprecision(17) << result.recurrent_relative_residual << "\n";
    output << "true_relative_residual " << std::setprecision(17) << result.true_relative_residual << "\n";
    output << "stopping_threshold_l2 " << std::setprecision(17) << result.stopping_threshold << "\n";
    write_vector(output, "x", result.solution);
    output << "end_solver\n";
}

struct BenchmarkRecord {
    std::string name;
    double preconditioner_setup_seconds = 0.0;
    std::vector<double> repeat_times_seconds;
    double median_solve_seconds = 0.0;
    double std_solve_seconds = 0.0;
    double median_total_seconds = 0.0;
    SolverResult diagnostic;
    struct TimedResult {
        bool converged = false;
        int iterations = 0;
        double true_relative_residual = 0.0;
    };
    std::vector<TimedResult> timed_results;
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) return 0.5 * (values[middle - 1] + values[middle]);
    return values[middle];
}

double population_std(const std::vector<double>& values) {
    double mean = 0.0;
    for (double value : values) mean += value;
    mean /= static_cast<double>(values.size());
    double sum = 0.0;
    for (double value : values) sum += (value - mean) * (value - mean);
    return std::sqrt(sum / static_cast<double>(values.size()));
}

BenchmarkRecord benchmark_solver(
    const MatrixFreeOperator& matrix,
    const std::vector<double>& b,
    double rtol,
    double atol,
    int maxiter,
    PreconditionerKind kind,
    const JacobiPreconditioner& jacobi,
    const LinePreconditioner& line,
    const std::string& name,
    double setup_seconds,
    int warmup,
    int repeats) {
    BenchmarkRecord record;
    record.name = name;
    record.preconditioner_setup_seconds = setup_seconds;
    record.diagnostic = solve_pcg(matrix, b, rtol, atol, maxiter, kind, jacobi, line);
    for (int index = 0; index < warmup; ++index) {
        solve_pcg(matrix, b, rtol, atol, maxiter, kind, jacobi, line);
    }
    for (int index = 0; index < repeats; ++index) {
        const auto start = std::chrono::steady_clock::now();
        const SolverResult timed = solve_pcg(matrix, b, rtol, atol, maxiter, kind, jacobi, line);
        const auto finish = std::chrono::steady_clock::now();
        record.repeat_times_seconds.push_back(
            std::chrono::duration<double>(finish - start).count());
        record.timed_results.push_back({
            timed.converged,
            timed.iterations,
            timed.true_relative_residual,
        });
    }
    const double b_norm = std::sqrt(squared_norm(b));
    const double relative_threshold = b_norm == 0.0 ? 0.0 : std::max(atol / b_norm, rtol);
    for (const BenchmarkRecord::TimedResult& timed : record.timed_results) {
        if (!timed.converged || timed.iterations <= 0 || !std::isfinite(timed.true_relative_residual) ||
            timed.true_relative_residual > relative_threshold) {
            throw std::runtime_error("timed solve failed the convergence or true-residual check");
        }
    }
    record.median_solve_seconds = median(record.repeat_times_seconds);
    record.std_solve_seconds = population_std(record.repeat_times_seconds);
    record.median_total_seconds = setup_seconds + record.median_solve_seconds;
    return record;
}

void write_benchmark_record(std::ofstream& output, const BenchmarkRecord& record) {
    output << "solver " << record.name << "\n";
    output << "preconditioner_setup_seconds " << std::setprecision(17)
           << record.preconditioner_setup_seconds << "\n";
    output << "repeat_times_seconds";
    for (double value : record.repeat_times_seconds) output << " " << std::setprecision(17) << value;
    output << "\n";
    output << "median_solve_seconds " << std::setprecision(17) << record.median_solve_seconds << "\n";
    output << "std_solve_seconds " << std::setprecision(17) << record.std_solve_seconds << "\n";
    output << "median_total_seconds " << std::setprecision(17) << record.median_total_seconds << "\n";
    output << "iterations " << record.diagnostic.iterations << "\n";
    output << "converged " << (record.diagnostic.converged ? 1 : 0) << "\n";
    output << "true_relative_residual " << std::setprecision(17)
           << record.diagnostic.true_relative_residual << "\n";
    output << "timed_converged";
    for (const BenchmarkRecord::TimedResult& timed : record.timed_results) {
        output << " " << (timed.converged ? 1 : 0);
    }
    output << "\n";
    output << "timed_iterations";
    for (const BenchmarkRecord::TimedResult& timed : record.timed_results) {
        output << " " << timed.iterations;
    }
    output << "\n";
    output << "timed_true_relative_residual";
    for (const BenchmarkRecord::TimedResult& timed : record.timed_results) {
        output << " " << std::setprecision(17) << timed.true_relative_residual;
    }
    output << "\n";
    output << "stopping_threshold_l2 " << std::setprecision(17)
           << record.diagnostic.stopping_threshold << "\n";
    output << "end_solver\n";
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: cpp_serial CASE OUTPUT [--benchmark]\n";
        return 2;
    }
    try {
        const CaseData data = read_case(argv[1]);
        const bool benchmark_mode = argc == 4 && std::string(argv[3]) == "--benchmark";
        if (argc == 4 && !benchmark_mode) throw std::runtime_error("unknown optional mode");
        const auto operator_start = std::chrono::steady_clock::now();
        const MatrixFreeOperator matrix(data);
        const auto operator_finish = std::chrono::steady_clock::now();
        const auto jacobi_start = std::chrono::steady_clock::now();
        const JacobiPreconditioner jacobi(data);
        const auto jacobi_finish = std::chrono::steady_clock::now();
        const auto line_start = std::chrono::steady_clock::now();
        const LinePreconditioner line(data);
        const auto line_finish = std::chrono::steady_clock::now();
        const double operator_setup_seconds = std::chrono::duration<double>(operator_finish - operator_start).count();
        const double jacobi_setup_seconds = std::chrono::duration<double>(jacobi_finish - jacobi_start).count();
        const double line_setup_seconds = std::chrono::duration<double>(line_finish - line_start).count();
        std::ofstream output(argv[2]);
        if (!output) throw std::runtime_error("cannot open output file");
        if (benchmark_mode) {
            const int warmup = 1;
            const int repeats = 7;
            const BenchmarkRecord cg = benchmark_solver(
                matrix, data.b, data.rtol, data.atol, data.maxiter,
                PreconditionerKind::None, jacobi, line, "cg", 0.0, warmup, repeats);
            const BenchmarkRecord jacobi_pcg = benchmark_solver(
                matrix, data.b, data.rtol, data.atol, data.maxiter,
                PreconditionerKind::Jacobi, jacobi, line, "jacobi_pcg",
                jacobi_setup_seconds, warmup, repeats);
            const BenchmarkRecord line_pcg = benchmark_solver(
                matrix, data.b, data.rtol, data.atol, data.maxiter,
                PreconditionerKind::Line, jacobi, line, "line_pcg",
                line_setup_seconds, warmup, repeats);
            output << "SC_CPP_BENCHMARK_V1\n";
            output << "n " << data.n << "\n";
            output << "epsilon " << std::setprecision(17) << data.epsilon << "\n";
            output << "representation matrix_free_five_point_stencil\n";
            output << "dof_order row_major_k=row*n+column\n";
            output << "warmup " << warmup << "\n";
            output << "repeats " << repeats << "\n";
            output << "operator_setup_seconds " << std::setprecision(17) << operator_setup_seconds << "\n";
            output << "jacobi_setup_seconds " << std::setprecision(17) << jacobi_setup_seconds << "\n";
            output << "line_setup_seconds " << std::setprecision(17) << line_setup_seconds << "\n";
            output << "timing_scope solve excludes input/output; total is preconditioner setup plus median solve\n";
            write_benchmark_record(output, cg);
            write_benchmark_record(output, jacobi_pcg);
            write_benchmark_record(output, line_pcg);
            output << "end\n";
            return 0;
        }
        std::vector<double> matrix_probe;
        std::vector<double> jacobi_probe;
        std::vector<double> line_probe;
        matrix.apply(data.probe, matrix_probe);
        jacobi.apply(data.probe, jacobi_probe);
        line.apply(data.probe, line_probe);
        const SolverResult cg = solve_pcg(matrix, data.b, data.rtol, data.atol, data.maxiter, PreconditionerKind::None, jacobi, line);
        const SolverResult jacobi_pcg = solve_pcg(matrix, data.b, data.rtol, data.atol, data.maxiter, PreconditionerKind::Jacobi, jacobi, line);
        const SolverResult line_pcg = solve_pcg(matrix, data.b, data.rtol, data.atol, data.maxiter, PreconditionerKind::Line, jacobi, line);
        output << "SC_CPP_RESULT_V1\n";
        output << "n " << data.n << "\n";
        output << "epsilon " << std::setprecision(17) << data.epsilon << "\n";
        output << "representation matrix_free_five_point_stencil\n";
        output << "dof_order row_major_k=row*n+column\n";
        output << "line_preconditioner M=I_kron_(T+2*epsilon/h^2_I) direct_A_block_diagonal\n";
        write_vector(output, "A_probe", matrix_probe);
        write_vector(output, "Jacobi_inverse_probe", jacobi_probe);
        write_vector(output, "Line_inverse_probe", line_probe);
        write_solver(output, "cg", cg);
        write_solver(output, "jacobi_pcg", jacobi_pcg);
        write_solver(output, "line_pcg", line_pcg);
        output << "end\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
