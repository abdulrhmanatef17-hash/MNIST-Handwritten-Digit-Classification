
import sys
import importlib.util

from pathlib import Path


# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

APPLICATION_NAME = "MNIST Classification AI"
APPLICATION_VERSION = "1.0.0"


# ==========================================================
# IMPORT USER INTERFACE
# ==========================================================

def load_user_interface():

    interface_path = (
        BASE_DIR / "GUI.py"
    )

    if not interface_path.is_file():

        raise FileNotFoundError(
            f"User Interface not found: {interface_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "user_interface",
        interface_path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ==========================================================
# MAIN APPLICATION
# ==========================================================

def main():

    print("=" * 70)
    print(APPLICATION_NAME.upper())
    print(f"Version: {APPLICATION_VERSION}")
    print("=" * 70)

    print("\nApplication Status: STARTING")
    print("Project Directory:", BASE_DIR)

    print("\nAvailable Models:")
    print("1. ResNet50 + SVM")
    print("2. ResNet50 End to End")
    print("3. Modified VGG16 End to End")

    try:

        interface = load_user_interface()

        print("\nUser Interface: LOADED")
        print("Launching Application...")

        return interface.run_application()

    except Exception as error:

        print("\nApplication Error:", error)

        return 1


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    sys.exit(main())
