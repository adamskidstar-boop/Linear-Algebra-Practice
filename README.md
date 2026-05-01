# Linear Algebra Practice

Linear Algebra Practice is a Streamlit app for college linear algebra students.
It focuses on structured practice, clean math rendering, and browser-based progress tracking.

## What the app does

- organizes the course into 4 groups
- includes 5 skills per group
- uses multiple-choice practice with rendered LaTeX and guided hints
- tracks progress in browser local storage on the same device
- includes group tests generated from the active skills in each group

The main app entrypoint is:

```bash
streamlit run app.py
```

## Course structure

- Group 1: Homework sets 1-3
- Group 2: Homework sets 4-5
- Group 3: Homework sets 6-8
- Group 4: Homework sets 9-10

## Local setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

To get a public judge-safe URL:

1. Push this project to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) or [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud).
3. Click `Create app`.
4. Select your repository and set the entrypoint file to `app.py`.
5. Choose an app URL subdomain if you want a cleaner link.
6. Deploy.

After deployment, Streamlit will give you a public URL in this format:

```text
https://your-app-name.streamlit.app
```

That is the link you can paste into your Codex Creator Challenge submission.

## Course data

The app reads its course content from:

- `math_tutor_data/practice_bank.json`
- `math_tutor_data/section_corpus.json`

## Tests

Run the linear algebra app regression suite with:

```bash
python3 -m unittest test_linear_algebra_practice.py
```
