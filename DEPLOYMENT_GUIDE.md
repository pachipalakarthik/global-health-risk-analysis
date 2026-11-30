# Deployment guide

The same `app.py`, model and reports serve local Streamlit, Docker and Streamlit Community Cloud. Community Cloud uses the GitHub repository and the Python requirements. Docker builds the supplied image for a separate local container.

## A. Docker Desktop on Windows

Install [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/), select the WSL 2 backend if available, and start Docker Desktop. In the project root, after Docker is ready, run:

```powershell
docker version
docker build -t global-health-app .
docker run --rm --name global-health-demo -p 8502:8501 global-health-app
```

Keep that terminal open and visit [localhost:8502](http://localhost:8502). Try **Prediction** with default inputs. In another terminal, use:

```powershell
Invoke-WebRequest http://localhost:8502/_stcore/health
docker ps
docker logs global-health-demo
docker stop global-health-demo
# Optional after stopping
docker image rm global-health-app
```

Expect HTTP 200 from the health endpoint. The host port is 8502 so the development server can use 8501. If 8502 is already used, substitute a free host port, such as `-p 8504:8501`. The image omits data, notebooks, and training services. Optional persistent local container logging can use `-v global-health-logs:/logs`. The Docker engine was unavailable in the generation workspace. Use these steps or the supplied GitHub Actions workflow to verify the real image.

## B. GitHub and CI

1. Install [Git for Windows](https://git-scm.com/install/windows). Create or sign in to your [GitHub account](https://github.com/). Create an empty repository. A private repository allows you to inspect what will be pushed before choosing any public visibility.
2. From the extracted root, initialize Git if needed, stage the checked-in application and reproducibility files, and review the staged paths. These commands omit the raw and cleaned data, prior notebooks, local databases and prediction logs. Before sharing derived reports and a model publicly, confirm you have permission to share those outputs under the dataset's terms.

```powershell
git init
git add .dvc dvc.yaml dvc.lock .dvcignore .gitignore data/raw/.gitignore 'data/raw/Global Health Statistics.csv.dvc'
git add .github .streamlit .dockerignore Dockerfile app.py main.py src tests requirements.txt requirements-dev.txt params.yaml
git add models reports prior_sprints/preprocessing_config.json prior_sprints/final_health_prevalence_model.joblib
git add README.md EXECUTION_GUIDE.md DEPLOYMENT_GUIDE.md MENTOR_DEMO_GUIDE.md TEST_REPORT.md FILE_MANIFEST.md
git diff --cached --stat
git commit -m "Complete Global Health ML and MLOps project"
git branch -M main
git remote add origin <your-repository-url>
git push -u origin main
```

Replace the remote placeholder before running the command. If Git requests identity, use `git config user.name "Your Name"` and `git config user.email "Your email"`. Existing clones can inspect their remote with `git remote -v`. Authenticate using GitHub's normal sign-in flow. In GitHub, open **Actions → Verify Global Health app** after pushing. The workflow installs dependencies, runs dataset-free tests, builds the inference image and checks container health. It performs no full-training run. See [GitHub's Python CI guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python).

DVC versions the large data using the local pointer and cache. To share the data across machines, add a remote that you control after checking redistribution rights. One local backup example, if you have a drive mounted as `D:`, is `dvc remote add -d backup D:/health-dvc-storage` and `dvc push`. The actual remote must be reachable from any machine expected to restore it. No remote is configured in the ZIP. See [DVC add](https://doc.dvc.org/command-reference/add) and [DVC repro](https://doc.dvc.org/command-reference/repro).

## C. Streamlit Community Cloud

1. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and create or sign into your account. Connect GitHub in the platform’s account flow and grant access to the repository you control.
2. Choose **Create app → Yup, I have an app**. Enter your repository, branch `main` and entry point `app.py`. In **Advanced settings**, select Python 3.12. Deploy.
3. Open the deployment logs if startup fails. Check that `requirements.txt`, the files in `models/`, and the lightweight `reports/` were pushed. The app consumes only the saved deployment artifacts.
4. Open the resulting app, test **Prediction**, and compare the displayed metrics with your local app. Copy the actual URL supplied by the platform for sharing. Cloud-local log files may be lost on restart or redeployment.

Account creation, repository authorization and the public app deployment require your participation. The package does not contain account secrets or a deployed URL. See [deploying a Community Cloud app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [connecting GitHub](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account).
