#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <iostream>
#include "dqn_agent.h"

namespace py = pybind11;

// Wrapper for DQN Agent to use with PyBullet
class DQNAgentWrapper {
public:
    DQNAgentWrapper(int state_dim, int action_dim)
        : agent_(state_dim, action_dim) {
        std::cout << "🧠 C++ DQN Agent initialized!" << std::endl;
        std::cout << "   State dim: " << state_dim << std::endl;
        std::cout << "   Action dim: " << action_dim << std::endl;
    }

    int act(const std::vector<float>& state) {
        return agent_.act(state);
    }

    int best_action(const std::vector<float>& state) {
        return agent_.best_action(state);
    }

    void remember(const std::vector<float>& state,
                  int action,
                  float reward,
                  const std::vector<float>& next_state,
                  bool done) {
        agent_.remember(state, action, reward, next_state, done);
    }

    float train_step() {
        return agent_.train_step();
    }

    void save(const std::string& filename) {
        agent_.save(filename.c_str());
    }

    void load(const std::string& filename) {
        agent_.load(filename.c_str());
    }

    void set_epsilon(float eps) {
        agent_.epsilon = eps;
    }

    float get_epsilon() const {
        return agent_.epsilon;
    }

private:
    DQNAgent agent_;
};

PYBIND11_MODULE(dqn_cpp, m) {
    m.doc() = "C++ DQN Agent for PyBullet - Fast Neural Network Training";

    py::class_<DQNAgentWrapper>(m, "DQNAgent")
        .def(py::init<int, int>(),
             py::arg("state_dim"),
             py::arg("action_dim"),
             "Initialize DQN agent with state/action dimensions")
        .def("act", &DQNAgentWrapper::act,
             py::arg("state"),
             "Select action using epsilon-greedy policy")
        .def("best_action", &DQNAgentWrapper::best_action,
             py::arg("state"),
             "Select best action (greedy)")
        .def("remember", &DQNAgentWrapper::remember,
             py::arg("state"),
             py::arg("action"),
             py::arg("reward"),
             py::arg("next_state"),
             py::arg("done"),
             "Store experience in replay buffer")
        .def("train_step", &DQNAgentWrapper::train_step,
             "Train on batch from replay buffer, returns loss")
        .def("save", &DQNAgentWrapper::save,
             py::arg("filename"),
             "Save model to file")
        .def("load", &DQNAgentWrapper::load,
             py::arg("filename"),
             "Load model from file")
        .def("set_epsilon", &DQNAgentWrapper::set_epsilon,
             py::arg("epsilon"),
             "Set exploration rate")
        .def("get_epsilon", &DQNAgentWrapper::get_epsilon,
             "Get current exploration rate");
}
