#pragma once

#include <pybind11/pybind11.h>

#include <string>
#include <unordered_map>
#include <utility>

namespace spiral {
namespace py = pybind11;

struct PairStats {
    double boundary = 0.0;
    double total = 0.0;
};

// Both optional boundary modules can be discovered on a machine that runs
// Python-owned streaming models. Keep their session copies independent.
class BoundaryState {
   protected:
    template <class Student>
    static py::object copy_boundary(py::object self, py::dict memo) {
        const auto &source = self.cast<const Student &>();
        py::object result = py::cast(Student(source));
        // Register before traversing links back into the Python model.
        memo[py::module_::import("builtins").attr("id")(self)] = result;
        auto &target = result.cast<Student &>();
        auto copy = py::module_::import("copy").attr("deepcopy");
        if (source.phase_ref_) {
            target.phase_ref_ = copy(source.phase_ref_, memo);
        }
        if (source.encoder_ref_) {
            target.encoder_ref_ = copy(source.encoder_ref_, memo);
        }
        return result;
    }

    py::dict export_boundary_state() const {
        py::dict state;
        py::dict pairs;
        for (const auto &entry : pair_stats_) {
            py::dict values;
            values["boundary"] = entry.second.boundary;
            values["total"] = entry.second.total;
            pairs[py::str(entry.first)] = values;
        }
        state["pair_stats"] = pairs;
        state["bias"] = bias_;
        state["threshold"] = threshold_;
        state["smoothing"] = smoothing_;
        state["fallback_bias"] = fallback_bias_;
        return state;
    }

    void restore_boundary_state(const py::dict &state) {
        auto get = state.attr("get");
        py::dict stats_dict = py::dict(get("pair_stats", py::dict()));
        std::unordered_map<std::string, PairStats> pairs;
        double total = 0.0, boundaries = 0.0;
        for (auto item : stats_dict) {
            py::dict values = py::cast<py::dict>(item.second);
            PairStats stats;
            stats.boundary = py::float_(values.attr("get")("boundary", 0.0));
            stats.total = py::float_(values.attr("get")("total", 0.0));
            total += stats.total;
            boundaries += stats.boundary;
            pairs.emplace(py::str(item.first).cast<std::string>(), stats);
        }
        const double bias = py::float_(get("bias", 0.0));
        const double threshold = py::float_(get("threshold", threshold_));
        const double smoothing = py::float_(get("smoothing", smoothing_));
        const double fallback_bias = py::float_(get("fallback_bias", fallback_bias_));
        // The serialized threshold already includes training-time adjustment.
        pair_stats_ = std::move(pairs);
        total_pairs_ = total;
        boundary_pairs_ = boundaries;
        bias_ = mean_boundary_rate_ = bias;
        threshold_ = threshold;
        smoothing_ = smoothing;
        fallback_bias_ = fallback_bias;
    }

    std::unordered_map<std::string, PairStats> pair_stats_;
    double bias_ = 0.0;
    double threshold_ = 0.55;
    double smoothing_ = 0.5;
    double fallback_bias_ = 0.12;
    double total_pairs_ = 0.0;
    double boundary_pairs_ = 0.0;
    double mean_boundary_rate_ = 0.0;
    py::object phase_ref_;
    py::object encoder_ref_;
};

}  // namespace spiral
