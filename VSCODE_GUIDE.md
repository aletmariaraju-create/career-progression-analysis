# Running this project in VS Code (step by step)

## 1. One-time setup
1. Install **Python 3.10+** (python.org; tick "Add Python to PATH" on Windows) and **VS Code** (code.visualstudio.com).
2. Unzip the project, then in VS Code: **File > Open Folder** and choose `career-progression-analysis`.
3. Click **Install** when VS Code offers the recommended extensions (Python, Jupyter).

## 2. Create the environment and install libraries
Open the terminal with **Terminal > New Terminal** and run:

**Windows (PowerShell)**
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
**Mac / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
If VS Code asks to use the new environment, click **Yes**. Otherwise press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, and pick `.venv`.
(Windows PowerShell blocked the script? Run `Set-ExecutionPolicy -Scope Process Bypass` first.)

## 3. Run each part
| What | How |
|---|---|
| Full analysis, tables and charts | Terminal: `python run_analysis.py` (results go to `outputs/`) |
| Dashboard | Terminal: `streamlit run app.py` (opens in your browser; stop with `Ctrl+C`) |
| Notebook | Open `notebooks/01_EDA_and_Modeling.ipynb`, choose the `.venv` kernel (top right), click **Run All** |
| Debug / one-click run | Run and Debug panel (`Ctrl+Shift+D`), pick "Run analysis" or "Streamlit dashboard", press the green play button |

Always run commands from the project root folder (where `app.py` is).

## 4. Push to GitHub from VS Code
1. Source Control icon (left bar) > **Initialize Repository**.
2. Type a message such as "Initial commit" and click **Commit** (choose "Yes" to stage all changes).
3. Click **Publish Branch**, sign in to GitHub, pick **Public**. Your repo is created and uploaded.
Then follow Section B of `GITHUB_AND_DEPLOY_GUIDE.md` to get the live Streamlit link.

## 5. Where to look when you explain the project
`src/features.py` (metrics) > `src/preprocessing.py` > `src/clustering.py` > `src/scoring.py` > `app.py`.

## Common problems
- **ModuleNotFoundError: src** : you are not in the project root folder.
- **streamlit not recognised** : the `.venv` is not activated; run the activate command again.
- **Notebook kernel missing** : pick the `.venv` interpreter, or run `pip install ipykernel`.
