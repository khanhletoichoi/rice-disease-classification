# Contribution Guidelines

## Git Workflow

1. Start on the feature branch assigned in [TASKS.md](TASKS.md). Update it from
   `origin/main` before development and resolve any conflicts on the feature branch.
2. Keep changes to the assigned model or application files. Coordinate edits to
   shared modules and configuration with the team leader.
3. Run `python -m tests.smoke_test` and any checks specific to your changes.
4. Use a descriptive commit message such as `feat: implement baseline CNN`.
   Push your feature branch and open a pull request into `main` with testing
   results and relevant run or checkpoint references.
5. Request review before merging. Do not push directly to `main` or force-push
   a shared branch.

## Training and Artifacts

- Use the fixed Train, Validation, and Test splits and the repository label
  mapping. Follow the [shared pipeline guide](docs/shared_pipeline.md) for
  preprocessing, seed, checkpoint selection, metrics, and latency measurement.
- Apply augmentation and compute class weights on Train only. Use Validation
  for model selection, then evaluate the selected checkpoint on Test.
- Include reproduction steps, experiment settings, and actual results with
  the relevant report section. Use Drive for checkpoints and commit only
  small result files. Keep datasets and credentials out of Git.
