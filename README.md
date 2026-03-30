# Computer Vision — course notes & projects

Personal repository of coursework materials, experiments, and reports for **graduate-level computer vision** studied at **[Abdullah Gül University (AGU)](https://www.agu.edu.tr/en)** during the master’s program.

This collection will be **updated throughout the semester** as new assignments, readings, and implementations are added.

## Current contents

| Item | Description |
|------|-------------|
| `CV_Assignment_Erol_Kuluslu_2540041025.ipynb` | Main assignment notebook: enhancement, filtering, frequency domain, edges, corners, planar rectification (Kodak subset, reproducible pipeline). |
| `CV_Assignment_Report_Erol_Kuluslu-1.pdf` | Written report accompanying the assignment (PDF export). |

Notebook outputs are **cleared** in Git to keep the repository small. Running the notebook locally will **download the Kodak PNG subset** into `./dataset/` and write figures to `./figures/`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Open the `.ipynb` in Jupyter, VS Code, or Cursor, select the `.venv` interpreter, then **Run All**. A network connection is required once for the dataset download cell.

## Repository layout (conventions)

- **Coursework sources** live at the repository root or in clearly named folders per course/module.
- **`dataset/`** and **`figures/`** are ignored by Git; regenerate them by executing the notebook.
- Dependencies are pinned loosely in **`requirements.txt`** for reproducibility across machines.

## Academic integrity

Materials here are for **personal study, portfolio, and instructor submission** as allowed by course policy. If you reuse any idea or code, cite the course and original sources appropriately.

## License

Content is provided for **educational and portfolio** use unless otherwise noted. Third-party data (e.g. Kodak test images) remain subject to their respective terms.

---

*Last README update: March 2026 · Repository maintained for the 2025–2026 academic year.*
