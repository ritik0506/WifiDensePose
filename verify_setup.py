"""
WiFiDensePose Setup Verification Script

Run this to check if everything is installed correctly.
Usage: python verify_setup.py
"""

import sys
import subprocess
from pathlib import Path
from importlib.util import find_spec


def check_python():
    """Check Python version."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        print("✓ Python 3.10+")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor} (need 3.10+)")
        return False


def check_package(name):
    """Check if a Python package is installed."""
    spec = find_spec(name)
    if spec is not None:
        print(f"✓ {name}")
        return True
    else:
        print(f"✗ {name} - install with: pip install -r requirements.txt")
        return False


def check_command(cmd):
    """Check if a command-line tool is available."""
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"✓ {cmd[0]}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"✗ {cmd[0]}")
        return False


def check_directories():
    """Check if required directories exist."""
    dirs = [
        'ml',
        'ml/data',
        'ml/models',
        'ml/training',
        'ml/inference',
        'app',
        'app/api',
        'app/services',
        'frontend',
        'frontend/src',
        'tests',
    ]
    
    all_exist = True
    for d in dirs:
        path = Path(d)
        if path.exists():
            print(f"✓ {d}/")
        else:
            print(f"✗ {d}/ - MISSING!")
            all_exist = False
    
    return all_exist


def check_files():
    """Check if critical files exist."""
    files = [
        'requirements.txt',
        'README.md',
        'run.ps1',
        'run.bat',
        '.env.example',
        'pyproject.toml',
        'ml/configs/base.yaml',
        'ml/models/wifi_densepose.py',
        'app/api/main.py',
        'frontend/package.json',
        'frontend/src/App.tsx',
    ]
    
    all_exist = True
    for f in files:
        path = Path(f)
        if path.exists():
            print(f"✓ {f}")
        else:
            print(f"✗ {f} - MISSING!")
            all_exist = False
    
    return all_exist


def main():
    """Run all checks."""
    print("\n" + "="*60)
    print("WiFiDensePose Setup Verification")
    print("="*60 + "\n")
    
    checks = {
        "Python Version": check_python,
        "Core Packages": lambda: all([
            check_package('torch'),
            check_package('numpy'),
            check_package('scipy'),
            check_package('pandas'),
            check_package('sklearn'),
            check_package('fastapi'),
            check_package('pydantic'),
        ]),
        "Optional Packages": lambda: all([
            check_package('pytest'),
            check_package('joblib'),
            check_package('serial'),  # pyserial
        ]),
        "System Tools": lambda: all([
            check_command(['python', '--version']),
            check_command(['pip', '--version']),
        ]),
        "Directories": check_directories,
        "Files": check_files,
    }
    
    results = {}
    for check_name, check_fn in checks.items():
        print(f"\n{check_name}:")
        print("-" * 40)
        try:
            results[check_name] = check_fn()
        except Exception as e:
            print(f"✗ Error: {e}")
            results[check_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("Summary:")
    print("="*60)
    
    all_passed = all(results.values())
    
    for check_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {check_name}")
    
    print("="*60)
    
    if all_passed:
        print("\n✓ All checks passed! Ready to use.\n")
        print("Next steps:")
        print("  1. Run: .\\run.ps1 install")
        print("  2. Collect data: .\\run.ps1 collect-data COM3 walking 60")
        print("  3. Start API: .\\run.ps1 api")
        print("  4. Start frontend: .\\run.ps1 frontend")
        return 0
    else:
        print("\n✗ Some checks failed. Please fix the issues above.\n")
        print("Install missing packages with:")
        print("  pip install -r requirements.txt\n")
        return 1


if __name__ == '__main__':
    sys.exit(main())
