# Helios source repository

This is the source repository of Helios, a C++ library for 3D plant and environmental simulation:
the core library is in `core/`, the plug-ins in `plugins/`, and the example projects in `samples/`.

**Before writing, reviewing, or debugging any code that calls the Helios API, read and follow
`utilities/agents/helios_agent_guide.md`.** This applies to a sample, a project under `projects/` or
`utilities/.scratch/`, a self-test, or a `main.cpp` the user hands you from anywhere. The guide holds
the API conventions (units, coordinate and angle conventions, call order, plug-in setup) and the
pitfalls that produce wrong results without an error.

The guide is written for an agent working in a user's own project. Two of its rules change inside
this repository: editing library sources in `core/` and `plugins/` is normal here, and tests are built
and run with `utilities/run_tests.sh` instead of a project's own build directory.

@utilities/agents/helios_agent_guide.md
