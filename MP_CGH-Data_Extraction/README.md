# MP_CGH

PyQt5 desktop application structure for CGH Spirometry AI analysis.

## Project Structure

- `src/` contains the Python package for the desktop application, including UI, extraction, and classification modules.
- `data/results/` is reserved for runtime-generated analysis outputs. It should not contain real patient data in Git.
- `data/layouts/` is reserved for user-created or runtime-generated layout configuration files.
- `src/mp_cgh/classification/fvl_detector_models/` is reserved for flow-volume loop detector model artifacts.
- `src/mp_cgh/classification/fvl_models/` is reserved for flow-volume loop classification model artifacts.
- `config/` is reserved for application configuration files.
- `docs/` is reserved for project documentation.

`report.pdf` is a runtime output and is overwritten when regenerated for a case.
