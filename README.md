# Engine Thermal System Simulator

An interactive Streamlit app that models heat transfer between engine oil, engine coolant, and a radiator. It displays engine coolant outlet, engine oil outlet, radiator coolant inlet, and radiator coolant outlet temperatures, and plots coolant temperatures over the first 60 seconds of operation.

The main dashboard shows steady-state predictions. The runtime graph shows a separate transient simulation that includes energy stored in the fluids. This is an educational model, not live vehicle telemetry.

## What you need

- A Windows computer with Python installed.
- The complete project folder, downloaded and extracted from its ZIP file.
- An internet connection to download Python and install the required packages.

You do not need GitHub Desktop, VS Code, or a GitHub account to run a downloaded copy.

## First-time setup on Windows

### 1. Install Python

Download Python from [python.org/downloads](https://www.python.org/downloads/) and complete the installation. If the installer offers **Add Python to PATH**, select it.

Close and reopen Command Prompt after installing Python. Check the installation:

```bat
py --version
```

### 2. Download the project

On the GitHub repository page, select **Code → Download ZIP**, then extract the ZIP file. Keep all project files and folders together, including supporting Python modules and the `.streamlit` folder if supplied.

Find the folder containing `streamlit_app.py` and `requirements.txt`.

### 3. Open Command Prompt in the project folder

Open that folder in File Explorer. Click the address bar, type `cmd`, and press **Enter**.

### 4. Create a Python environment

Run:

```bat
py -m venv .venv
```

This creates a local environment for the app's packages. The commands below use that environment directly, so no activation command is needed.

### 5. Install the required packages

Run:

```bat
.venv\Scripts\python -m pip install -r requirements.txt
```

If your copy does not include `requirements.txt`, use:

```bat
.venv\Scripts\python -m pip install streamlit numpy pandas plotly
```

### 6. Start the app

Run:

```bat
.venv\Scripts\python -m streamlit run streamlit_app.py
```

The app should open in your browser. If it does not, open **http://localhost:8501** or the local URL printed in the terminal.

Keep Command Prompt open while using the app. Press **Ctrl+C** in Command Prompt to stop it.

## Running the app again

Open Command Prompt in the same project folder and run:

```bat
.venv\Scripts\python -m streamlit run streamlit_app.py
```

You do not need to reinstall Python or the packages each time. If an updated project changes `requirements.txt`, repeat the package-installation command before starting the app.

## Troubleshooting

| Problem | What to do |
|---|---|
| `py` is not recognized | Reopen Command Prompt after installing Python. Try `python --version`; if that works, use `python -m venv .venv` to create the environment. |
| `streamlit_app.py` cannot be found | Open Command Prompt in the extracted folder that contains that file. If the app has a different filename, use that filename in the launch command. |
| `ModuleNotFoundError` | Run the package-installation command from step 5, then launch the app using the command from step 6. |
| Another project module cannot be found | Download and extract the complete project rather than only `streamlit_app.py`. |
| The browser does not open | Enter the local URL printed in Command Prompt, usually `http://localhost:8501`. |
| Port 8501 is already in use | Stop the previous app with Ctrl+C, or append `--server.port 8502` to the launch command and open the URL printed in the terminal. |

## Using a hosted copy

If the project owner provides a deployed app link, open that link in a browser. Visitors to a hosted copy do not need to install Python or download the code. A GitHub repository link by itself is the source code, not a running app.

## Documentation

- [Streamlit installation instructions](https://docs.streamlit.io/get-started/installation/command-line)
- [Running a Streamlit app](https://docs.streamlit.io/develop/concepts/architecture/run-your-app)
