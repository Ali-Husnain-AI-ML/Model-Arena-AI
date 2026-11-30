
from pathlib import Path

from app.tools import save_experiment_report


def main():

    print("\nMODEL ARENA AI - FILE SAVER TEST")

    # Save the first experiment report
    result = save_experiment_report(1)

    print("\nReport Status:", result["status"])

    print("\nMarkdown Report:")
    print(result["markdown_report"])

    print("\nJSON Report:")
    print(result["json_report"])

    # Verify files exist
    markdown_exists = Path(
        result["markdown_report"]
    ).exists()

    json_exists = Path(
        result["json_report"]
    ).exists()

    print("\nMarkdown Exists:", markdown_exists)
    print("JSON Exists:", json_exists)

    if markdown_exists and json_exists:
        print("\nFILE SAVER TEST SUCCESSFUL!")
    else:
        print("\nREPORT GENERATION FAILED!")


if __name__ == "__main__":
    main()
