"""
Setup script to create virtual environments for each BBO optimizer.
Each optimizer gets its own isolated environment with specific dependencies.

Recreates the 9 environments needed for the full 8-optimizer × 14-benchmark test suite:
  Optimizer envs: baseline_env, hebo_env, turbo_env, optuna_env, jetbrains_env, rapids_env
  Benchmark envs: benchmark_env, bbob_env, hpob_env

Usage:
    python setup_environments.py          # Interactive setup (prompts before overwrite)
    python setup_environments.py --force  # Non-interactive (recreate all)
"""

import os
import subprocess
import sys
import urllib.request
import zipfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Define environments and their requirements
ENVIRONMENTS = {
    "hebo_env": {
        "requirements": os.path.join(SCRIPT_DIR, "hebo_bbo", "HEBO", "requirements.txt"),
        "extra_packages": ["bayesmark", "torch", "pymoo==0.5.0", "gpytorch", "GPy", "pandas"],
        "install_editable": os.path.join(SCRIPT_DIR, "hebo_bbo", "HEBO"),
        "python_version": "3.7",
        "post_install": "fix_hebo_imports"
    },
    "jetbrains_env": {
        "requirements": os.path.join(SCRIPT_DIR, "jetbrains_bbo", "environment.txt"),
        "extra_packages": [
            "bayesmark",
            "git+https://github.com/uber-research/TuRBO.git@master",
            "scikit-optimize==0.8.dev0",
            "pyaml>=16.9",
        ],
        "python_version": "3.6",
        "post_install": "patch_jetbrains"
    },
    "optuna_env": {
        "requirements": os.path.join(SCRIPT_DIR, "optuna_bbo", "environment.txt"),
        "extra_packages": [
            "bayesmark",
            "git+https://github.com/uber-research/TuRBO.git@master",
        ],
        "python_version": "3.6",
        "post_install": "patch_bayesmark"
    },
    "rapids_env": {
        "requirements": None,
        "extra_packages": [
            "numpy<2.0",
            "pandas",
            "scipy",
            "scikit-learn",
            "scikit-optimize",
            "pySOT",
            "bayesmark",
            "importlib-metadata",
            "git+https://github.com/uber-research/TuRBO.git@master",
        ],
        "python_version": "3.7",
        "post_install": "patch_rapids"
    },
    "turbo_env": {
        "requirements": os.path.join(SCRIPT_DIR, "turbo_bbo", "requirements.txt"),
        "extra_packages": [
            "numpy<2.0",
            "pandas",
            "scipy",
            "scikit-learn",
            "scikit-optimize",
            "bayesmark",
            "gpytorch",
            "importlib-metadata",
        ],
        "python_version": "3.7",
        "post_install": "patch_turbo_skopt"
    },
    "baseline_env": {
        "requirements": None,
        "extra_packages": ["numpy", "pandas", "scipy", "bayesmark"],
        "python_version": "3.7"
    },
    "benchmark_env": {
        "requirements": None,
        "extra_packages": [
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "bayesmark",
            "pyyaml",
            "xarray",
            "ujson",
            "xgboost",
            "ConfigSpace==1.2.2",
            "onnxruntime",
        ],
        "python_version": None,  # Use system Python (3.12+)
        "post_install": "patch_bayesmark"
    },
    "hpob_env": {
        "requirements": None,
        "extra_packages": [
            "numpy",
            "ujson",
            "xgboost",
            "scipy"
        ],
        "python_version": None,  # Use system Python (3.12)
        "post_install": None
    },
    "bbob_env": {
        "requirements": None,
        "extra_packages": [
            "numpy",
            "scipy",
            "coco-experiment",
        ],
        "python_version": None,  # Uses system Python 3.12 (COCO requires 3.8+)
        "post_install": None,
    },
}


def get_python_executable(version):
    """Get the Python executable for a specific version using pyenv or module system."""
    if version is None:
        return sys.executable

    # Try pyenv first
    pyenv_root = os.environ.get('PYENV_ROOT', os.path.join(os.path.expanduser("~"), ".pyenv"))

    if os.path.exists(pyenv_root):
        versions_dir = os.path.join(pyenv_root, "versions")
        if os.path.exists(versions_dir):
            installed_versions = []
            for v in os.listdir(versions_dir):
                if v.startswith(version + "."):
                    installed_versions.append(v)

            if installed_versions:
                installed_versions.sort(reverse=True)
                selected_version = installed_versions[0]

                python_exe = os.path.join(versions_dir, selected_version, "bin", "python")
                if os.path.exists(python_exe):
                    print(f"Using Python {selected_version} from pyenv")
                    return python_exe

    # Try system Python with version suffix (e.g., python3.7)
    python_versioned = f"python{version}"
    try:
        result = subprocess.run(['which', python_versioned],
                              capture_output=True, text=True, check=False)
        if result.returncode == 0:
            python_exe = result.stdout.strip()
            print(f"Using system Python: {python_exe}")
            return python_exe
    except Exception:
        pass

    # Try environment modules (HPC systems like CLAIX)
    try:
        result = subprocess.run(['module', 'avail', 'Python'],
                              capture_output=True, text=True, check=False)
        if result.returncode == 0:
            print(f"INFO: Python modules available via 'module load Python/{version}.X'")
            print(f"      Please load the module manually and re-run setup.")
            print(f"      Example: module load Python/{version}.5")
    except Exception:
        pass

    print(f"ERROR: Python {version} not found.")
    print(f"Options:")
    print(f"  1. Install via pyenv: pyenv install {version}.X")
    print(f"  2. Use module system: module load Python/{version}.X")
    print(f"  3. Install system package: apt install python{version} (Debian/Ubuntu)")
    return None


def fix_hebo_imports(venv_path):
    """Fix HEBO imports for pymoo 0.5.0 compatibility and patch bayesmark."""
    evolution_optimizer_path = os.path.join(
        SCRIPT_DIR, "hebo_bbo", "HEBO", "hebo", "acq_optimizers", "evolution_optimizer.py"
    )

    if not os.path.exists(evolution_optimizer_path):
        print(f"Warning: Could not find {evolution_optimizer_path}")
        return

    print("Fixing HEBO pymoo imports...")
    with open(evolution_optimizer_path, 'r') as f:
        content = f.read()

    content = content.replace(
        "from pymoo.algorithms.so_genetic_algorithm import GA",
        "from pymoo.algorithms.soo.nonconvex.ga import GA"
    )
    content = content.replace(
        "from pymoo.algorithms.nsga2 import NSGA2",
        "from pymoo.algorithms.moo.nsga2 import NSGA2"
    )
    content = content.replace(
        "from pymoo.model.problem import Problem",
        "from pymoo.core.problem import Problem"
    )
    content = content.replace(
        "from pymoo.configuration import Configuration\nfrom ..design_space.design_space import DesignSpace\nfrom ..acquisitions.acq import Acquisition\nConfiguration.show_compile_hint = False",
        "# from pymoo.config import Config\nfrom ..design_space.design_space import DesignSpace\nfrom ..acquisitions.acq import Acquisition\n# Config.warnings['not_compiled'] = False  # Not needed in pymoo 0.5.0"
    )

    with open(evolution_optimizer_path, 'w') as f:
        f.write(content)

    print("[OK] HEBO imports fixed")

    # Also patch bayesmark and pandas
    patch_bayesmark(venv_path)
    fix_pandas_append(venv_path)


def get_site_packages(venv_path):
    """Get the site-packages directory for a virtual environment."""
    if os.name == 'nt':
        return os.path.join(venv_path, "Lib", "site-packages")
    else:
        import glob
        site_packages_pattern = os.path.join(venv_path, "lib", "python*", "site-packages")
        site_packages_matches = glob.glob(site_packages_pattern)
        if site_packages_matches:
            return site_packages_matches[0]
        else:
            print("Warning: Could not find site-packages directory")
            return None


def patch_bayesmark(venv_path):
    """Patch bayesmark to remove deprecated load_boston and fix NumPy 2.0 compatibility."""
    site_packages = get_site_packages(venv_path)
    if not site_packages:
        return

    data_py = os.path.join(site_packages, "bayesmark", "data.py")
    constants_py = os.path.join(site_packages, "bayesmark", "constants.py")
    space_py = os.path.join(site_packages, "bayesmark", "space.py")

    # Patch data.py
    if os.path.exists(data_py):
        print("Patching bayesmark/data.py to remove load_boston...")
        with open(data_py, 'r') as f:
            content = f.read()
        content = content.replace(
            '"boston": (datasets.load_boston, ProblemType.reg),',
            '# "boston": (datasets.load_boston, ProblemType.reg),  # Removed: deprecated in sklearn 1.2+'
        )
        with open(data_py, 'w') as f:
            f.write(content)
        print("[OK] data.py patched")

    # Patch constants.py
    if os.path.exists(constants_py):
        print("Patching bayesmark/constants.py to remove boston...")
        with open(constants_py, 'r') as f:
            content = f.read()
        content = content.replace(
            'DATA_LOADER_NAMES = ("breast", "digits", "iris", "wine", "boston", "diabetes")',
            'DATA_LOADER_NAMES = ("breast", "digits", "iris", "wine", "diabetes")  # Removed "boston" - deprecated in sklearn 1.2+'
        )
        with open(constants_py, 'w') as f:
            f.write(content)
        print("[OK] constants.py patched")

    # Patch space.py for NumPy 2.0
    if os.path.exists(space_py):
        print("Patching bayesmark/space.py for NumPy 2.0 compatibility...")
        with open(space_py, 'r') as f:
            content = f.read()
        content = content.replace('np.float_', 'np.float64')
        content = content.replace('np.unicode_', 'np.str_')
        with open(space_py, 'w') as f:
            f.write(content)
        print("[OK] space.py patched")

    print("[OK] bayesmark fully patched")


def fix_pandas_append(venv_path):
    """Fix pandas DataFrame.append() calls in HEBO for pandas 2.0+."""
    hebo_py = os.path.join(SCRIPT_DIR, "hebo_bbo", "HEBO", "hebo", "optimizers", "hebo.py")

    if not os.path.exists(hebo_py):
        print(f"Warning: Could not find {hebo_py}")
        return

    print("Fixing pandas DataFrame.append() calls in HEBO...")
    with open(hebo_py, 'r') as f:
        content = f.read()

    content = content.replace(
        "rec      = rec.append(rand_rec, ignore_index = True)",
        "rec      = pd.concat([rec, rand_rec], ignore_index=True)"
    )
    content = content.replace(
        "self.X   = self.X.append(XX, ignore_index = True)",
        "self.X   = pd.concat([self.X, XX], ignore_index=True)"
    )

    with open(hebo_py, 'w') as f:
        f.write(content)

    print("[OK] pandas append() fixed")


def patch_scikit_optimize(venv_path):
    """Patch scikit-optimize for NumPy 2.0 and sklearn compatibility."""
    site_packages = get_site_packages(venv_path)
    if not site_packages:
        return

    searchcv_py = os.path.join(site_packages, "skopt", "searchcv.py")
    space_py = os.path.join(site_packages, "skopt", "space", "space.py")

    if os.path.exists(searchcv_py):
        print("Patching skopt/searchcv.py for MaskedArray...")
        with open(searchcv_py, 'r') as f:
            content = f.read()
        content = content.replace(
            "from sklearn.utils.fixes import MaskedArray",
            "# MaskedArray was removed from sklearn.utils.fixes, use numpy directly\nfrom numpy.ma import MaskedArray"
        )
        with open(searchcv_py, 'w') as f:
            f.write(content)
        print("[OK] searchcv.py patched")

    if os.path.exists(space_py):
        print("Patching skopt/space/space.py for np.float...")
        with open(space_py, 'r') as f:
            content = f.read()
        content = content.replace(
            "name=None, dtype=np.float):",
            "name=None, dtype=np.float64):"
        )
        content = content.replace(
            "not in [float, np.float, np.float16, np.float32, np.float64]:",
            "not in [float, np.float16, np.float32, np.float64]:"
        )
        with open(space_py, 'w') as f:
            f.write(content)
        print("[OK] space.py patched")

    print("[OK] scikit-optimize fully patched")


def patch_jetbrains(venv_path):
    """Patch JetBrains environment with bayesmark and scikit-optimize fixes."""
    patch_bayesmark(venv_path)
    patch_scikit_optimize(venv_path)


def patch_rapids(venv_path):
    """Patch Rapids environment with bayesmark and scikit-optimize fixes."""
    patch_bayesmark(venv_path)
    patch_scikit_optimize(venv_path)
    patch_turbo_skopt(venv_path)


def patch_turbo_skopt(venv_path):
    """Patch scikit-optimize for Python 3.7 compatibility (importlib.metadata issue)."""
    site_packages = get_site_packages(venv_path)
    if not site_packages:
        return
    skopt_init = os.path.join(site_packages, "skopt", "__init__.py")

    if not os.path.exists(skopt_init):
        print(f"Warning: Could not find {skopt_init}")
        return

    print("Patching skopt/__init__.py for Python 3.7 compatibility...")
    with open(skopt_init, 'r') as f:
        content = f.read()

    if "importlib_metadata" in content:
        print("[OK] skopt already patched")
        return

    content = content.replace(
        "from importlib.metadata import version, PackageNotFoundError",
        "try:\n    from importlib.metadata import version, PackageNotFoundError\nexcept ImportError:\n    from importlib_metadata import version, PackageNotFoundError"
    )

    with open(skopt_init, 'w') as f:
        f.write(content)
    print("[OK] skopt importlib.metadata patched")


def create_venv(env_name, env_config, force=False):
    """Create a virtual environment with specified configuration."""
    venv_path = os.path.join(SCRIPT_DIR, "venvs", env_name)

    print(f"\n{'='*60}")
    print(f"Creating environment: {env_name}")
    print(f"{'='*60}")

    # Check if environment already exists
    if os.path.exists(venv_path):
        if not force:
            response = input(f"Environment {env_name} already exists. Recreate? (y/n): ")
            if response.lower() != 'y':
                print(f"Skipping {env_name}")
                return True
        print(f"Removing existing environment...")
        import shutil
        shutil.rmtree(venv_path)

    # Determine which Python to use
    python_version = env_config.get("python_version")
    if python_version:
        python_exe = get_python_executable(python_version)
        if not python_exe:
            print(f"ERROR: Could not find Python {python_version}. Skipping {env_name}.")
            return False
    else:
        python_exe = sys.executable

    # Create virtual environment
    print(f"Creating virtual environment at {venv_path}...")
    print(f"Using Python: {python_exe}")
    try:
        subprocess.run([python_exe, "-m", "venv", venv_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Failed to create environment: {e}")
        return False

    # Get pip/python paths
    if os.name == 'nt':
        pip_path = os.path.join(venv_path, "Scripts", "pip.exe")
        python_path = os.path.join(venv_path, "Scripts", "python.exe")
    else:
        pip_path = os.path.join(venv_path, "bin", "pip")
        python_path = os.path.join(venv_path, "bin", "python")

    # Upgrade pip
    print("Upgrading pip...")
    subprocess.run([python_path, "-m", "pip", "install", "--upgrade", "pip"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Install requirements from file
    if env_config.get("requirements") and os.path.exists(env_config["requirements"]):
        print(f"Installing requirements from {env_config['requirements']}...")
        try:
            subprocess.run([pip_path, "install", "-r", env_config["requirements"]],
                          check=True)
        except subprocess.CalledProcessError as e:
            print(f"Warning: Some requirements failed to install: {e}")

    # Install extra packages
    if env_config.get("extra_packages"):
        print(f"Installing extra packages...")
        for package in env_config["extra_packages"]:
            print(f"  Installing {package}...")
            try:
                if os.path.isdir(package):
                    subprocess.run([pip_path, "install", "-e", package], check=True)
                else:
                    subprocess.run([pip_path, "install", package], check=True)
            except subprocess.CalledProcessError as e:
                print(f"Warning: Failed to install {package}: {e}")

    # Install editable package
    if env_config.get("install_editable"):
        package_path = env_config["install_editable"]
        print(f"Installing {package_path} in editable mode...")
        try:
            subprocess.run([pip_path, "install", "-e", package_path], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Warning: Failed to install editable package: {e}")

    # Run post-install fixes
    if env_config.get("post_install"):
        post_install_func = env_config["post_install"]
        if post_install_func == "fix_hebo_imports":
            fix_hebo_imports(venv_path)
        elif post_install_func == "patch_bayesmark":
            patch_bayesmark(venv_path)
        elif post_install_func == "patch_jetbrains":
            patch_jetbrains(venv_path)
        elif post_install_func == "patch_rapids":
            patch_rapids(venv_path)
        elif post_install_func == "patch_turbo_skopt":
            patch_turbo_skopt(venv_path)

    print(f"[OK] Environment {env_name} created successfully!")
    return True


def download_hpob_files():
    """Download HPO-B handler and data files automatically."""
    print("\n" + "="*60)
    print("Checking HPO-B Benchmark Files")
    print("="*60)

    handler_path = os.path.join(SCRIPT_DIR, "benchmarks", "hpob_handler_lib.py")
    data_dir = os.path.join(SCRIPT_DIR, "hpob-data")
    data_zip = os.path.join(SCRIPT_DIR, "hpob-data.zip")

    handler_url = "https://raw.githubusercontent.com/machinelearningnuremberg/HPO-B/main/hpob_handler.py"
    data_url = "https://rewind.tf.uni-freiburg.de/index.php/s/xdrJQPCTNi2zbfL/download/hpob-data.zip"

    needs_download = False

    if not os.path.exists(handler_path):
        print(f"Missing: hpob_handler_lib.py")
        needs_download = True
    else:
        print(f"[OK] Found: hpob_handler_lib.py")

    if not os.path.exists(data_dir):
        print(f"Missing: hpob-data/ directory")
        needs_download = True
    else:
        print(f"[OK] Found: hpob-data/ directory")

    if not needs_download:
        print("\n[OK] All HPO-B files present, skipping download")
        return True

    print("\nHPO-B files missing. Download now? (221MB total)")
    response = input("Download? (y/n): ")

    if response.lower() != 'y':
        print("\nSkipping HPO-B download. HPO-B-5527 benchmark will not be available.")
        return False

    try:
        if not os.path.exists(handler_path):
            print(f"\nDownloading hpob_handler_lib.py...")
            urllib.request.urlretrieve(handler_url, handler_path)
            with open(handler_path, 'r') as f:
                content = f.read()
            if 'import sys' not in content[:200]:
                content = content.replace('import os\n', 'import os\nimport sys\n')
                with open(handler_path, 'w') as f:
                    f.write(content)
            print(f"[OK] Downloaded: hpob_handler_lib.py")

        if not os.path.exists(data_dir):
            if not os.path.exists(data_zip):
                print(f"\nDownloading hpob-data.zip (221MB, this may take a few minutes)...")

                def reporthook(blocknum, blocksize, totalsize):
                    downloaded = blocknum * blocksize
                    if totalsize > 0:
                        percent = min(downloaded * 100.0 / totalsize, 100)
                        mb_downloaded = downloaded / (1024 * 1024)
                        mb_total = totalsize / (1024 * 1024)
                        print(f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end='')

                urllib.request.urlretrieve(data_url, data_zip, reporthook=reporthook)
                print()
                print(f"[OK] Downloaded: hpob-data.zip")

            print(f"\nExtracting hpob-data.zip...")
            with zipfile.ZipFile(data_zip, 'r') as zip_ref:
                zip_ref.extractall(SCRIPT_DIR)
            print(f"[OK] Extracted: hpob-data/")

            if os.path.exists(data_zip):
                os.remove(data_zip)
                print(f"[OK] Cleaned up: hpob-data.zip")

        print("\n[OK] All HPO-B files ready!")
        return True

    except Exception as e:
        print(f"\n[ERROR] Error downloading HPO-B files: {e}")
        print("\nYou can manually download later:")
        print(f"  1. wget {handler_url} -O benchmarks/hpob_handler_lib.py")
        print(f"  2. wget {data_url}")
        print(f"  3. unzip hpob-data.zip")
        return False


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Setup BBO benchmark virtual environments")
    parser.add_argument("--force", action="store_true", help="Recreate all environments without prompting")
    args = parser.parse_args()

    print("="*60)
    print("BBO Optimizer Virtual Environment Setup")
    print("="*60)
    print(f"Base directory: {SCRIPT_DIR}")
    print(f"Platform: {sys.platform}")
    print(f"\nThis script will create {len(ENVIRONMENTS)} virtual environments:")
    for env_name in ENVIRONMENTS.keys():
        python_ver = ENVIRONMENTS[env_name].get("python_version", "system")
        print(f"  - {env_name} (Python {python_ver})")
    print("\nOptimizers:")
    print("  - baseline_env: RandomSearch baseline")
    print("  - hebo_env: HEBO optimizer")
    print("  - jetbrains_env: SpaceDecay optimizer (Python 3.6)")
    print("  - optuna_env: MKSTuRBO optimizer (Python 3.6)")
    print("  - rapids_env: TuRBO/SkOpt/PySOT optimizers")
    print("  - turbo_env: TuRBO optimizer (turbo_bbo submission)")
    print("\nBenchmarks:")
    print("  - benchmark_env: Core benchmarks (MechBench, Bayesmark, LCBench, HPO-B)")
    print("  - bbob_env: BBOB benchmark (Python 3.8+, COCO library)")
    print("  - hpob_env: HPO-B tabular benchmark (standalone)")
    print()

    if not args.force:
        response = input("Continue with setup? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return

    # Download HPO-B files if needed
    download_hpob_files()

    # Create venvs directory
    venvs_dir = os.path.join(SCRIPT_DIR, "venvs")
    os.makedirs(venvs_dir, exist_ok=True)

    # Create each environment
    success_count = 0
    for env_name, env_config in ENVIRONMENTS.items():
        if create_venv(env_name, env_config, force=args.force):
            success_count += 1

    print(f"\n{'='*60}")
    print(f"Setup Complete: {success_count}/{len(ENVIRONMENTS)} environments created")
    print(f"{'='*60}")

    print(f"\nNext steps:")
    print(f"1. Quick test: TEST_ITERS=1 TEST_BATCH=2 python3 test_all_optimizers.py")
    print(f"2. Full test:  python3 test_all_optimizers.py")
    print(f"3. SLURM run:  sbatch run_bbo_benchmark.slurm")


if __name__ == "__main__":
    main()
