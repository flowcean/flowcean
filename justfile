set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

[no-exit-message]
check: check-uv check-pre-commit check-types check-deptry

check-uv:
  @echo "🚀 Checking lock file consistency with 'pyproject.toml'"
  @uv lock --locked

check-pre-commit:
  @echo "🚀 Checking code style: Running pre-commit"
  @uv run pre-commit run --all-files

check-types:
  @echo "🚀 Static type checking: Running basedpyright"
  @uv run --all-packages --all-extras basedpyright

check-deptry:
  @echo "🚀 Checking for obsolete dependencies: Running deptry"
  @uv run deptry src

test:
  @echo "🚀 Testing code: Running pytest"
  @uv run python -m pytest tests --cov --cov-config=pyproject.toml

package:
  @echo "🚀 Building package distributions"
  @rm -rf dist
  @uv build --no-sources

docs:
  @echo "Building documentation with Zensical"
  @uv run --only-group docs zensical build --strict

docs-serve:
  @echo "Serving documentation with Zensical"
  @uv run --only-group docs zensical serve

examples: examples-alp examples-boiler examples-callbacks examples-coffee_machine examples-dainarx examples-famos examples-linear_data examples-one_tank examples-robot_localization_failure examples-energy_system examples-xor examples-trace_prediction examples-hs-simple examples-hybrid_systems examples-simulated_hybrid_system examples-system_behavior_learning

data-alp:
  @uv run --no-project -- python examples/automatic_lashing_platform/download_data.py

examples-alp:
  @echo "🚀 Running example: Automatic Lashing Platform"
  @uv run --directory ./examples/automatic_lashing_platform/ run.py

examples-boiler:
  @echo "🚀 Running example: Boiler"
  @uv run --directory ./examples/boiler/ run.py

examples-coffee_machine:
  @echo "🚀 Running example: Coffee Machine"
  @uv run --directory ./examples/coffee_machine/ run.py

examples-callbacks:
  @echo "🚀 Running example: Callbacks"
  @uv run --directory ./examples/callbacks/ run.py

examples-dainarx:
  @echo "Running example: Dainarx sampled-system identification"
  @uv run --directory ./examples/dainarx/ python run.py

examples-famos:
  @echo "Running example: FaMoS-DTW sampled thermostat identification"
  @uv run --directory ./examples/famos/ python run.py

examples-mmsr:
  @echo "Running example: MMSR sampled thermostat mappings and guards"
  @JULIA_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --directory ./examples/mmsr/ python run.py

examples-ddtig:
  @echo "🚀 Running example: DDTIG"
  @uv run --directory ./examples/ddtig/ run.py

examples-linear_data:
  @echo "🚀 Running example: Linear Data"
  @uv run --directory ./examples/linear_data/ run.py

examples-one_tank:
  @echo "🚀 Running example: One Tank"
  @uv run --directory ./examples/one_tank/ run_offline.py
  @uv run --directory ./examples/one_tank/ run_incremental.py

examples-robot_localization_failure:
  @echo "🚀 Running example: Robot Localization Failure"
  @uv run --directory ./examples/robot_localization_failure/ run.py

examples-energy_system:
  echo "🚀 Running example: Energy System"
  @uv run --directory ./examples/energy_system/ run_only_short.py

examples-xor:
  @echo "🚀 Running example: XOR"
  @uv run --directory ./examples/xor/ run.py

examples-trace_prediction:
  @echo "🚀 Running example: Trace Prediction"
  @uv run --directory ./examples/trace_prediction/ python run.py

examples-hs-simple:
  @echo "🚀 Running example: Minimal Hybrid System"
  @uv run --directory ./examples/hs-simple/ python main.py

examples-hybrid_systems:
  @echo "🚀 Running example: Hybrid Systems"
  @uv run --directory ./examples/hybrid_systems/ python run.py
  @uv run --directory ./examples/hybrid_systems/ python export_graphs.py
  @echo "Running example: Duffing Oscillator"
  @uv run --directory ./examples/hybrid_systems/ python duffing_oscillator.py
  @echo "Running example: Wind Turbine"
  @uv run --directory ./examples/hybrid_systems/ python wind_turbine.py

examples-simulated_hybrid_system:
  @echo "🚀 Running example: Simulated Hybrid System"
  @uv run --directory ./examples/simulated_hybrid_system/ python run.py

examples-system_behavior_learning:
  @echo "🚀 Running example: System Behavior Learning"
  @uv run pytest examples/system_behavior_learning -q
  @uv run --directory ./examples/system_behavior_learning/ python run.py
  @uv run --directory ./examples/system_behavior_learning/ python run_path_representatives.py --output-dir outputs
