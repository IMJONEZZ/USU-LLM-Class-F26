Training
========

The model is ``MODEL_NAME`` from :mod:`src.config`, fine-tuned with LoRA on the
learner's history. Each training example is one answered question. Its prompt
holds up to the 5 records before it, and its completion is ``" Yes"`` or
``" No"`` for whether the learner answered correctly.

Splits
------

The examples keep their time order. The oldest train the model, the next
``VAL_FRAC`` validate it and the newest ``TEST_FRAC`` test it. For tuning,
:func:`src.train.time_folds` builds forward-chaining folds, so a prompt never
holds an answer from its own future.

Retrain with more data
----------------------

1. Add rows to ``data/data.jsonl``.
2. Download the base model once::

       make run_modal_function FUNC=download_original_model

3. Pick settings. Each function below takes an ``out`` argument for its
   results (see :doc:`api`):

   ``sweep``
       Runs every config in ``SWEEP`` for every seed.

   ``tune``
       Searches ``SEARCH_SPACE`` with Optuna, or ``FINAL_SPACE`` in grid mode.

   ``final``
       Trains ``FINAL_CONFIG`` once per seed, scores the test split, and
       scores the untrained base model as a baseline. It saves each adapter
       under ``final_seed<seed>`` on the runs volume.

   For example::

       make run_modal_function FUNC=final

4. Set ``SERVED_MODEL`` in ``src/config.py`` to the adapter folder to serve,
   then merge it into a 16-bit model for vLLM::

       make run_modal_function FUNC=merge_adapter

5. Deploy::

       make deploy_server

``train_on_gpu`` is the function behind all of these. Run without a config
(``make run_modal_function`` with its default, ``FUNC=train_on_gpu``), it does
one full run and saves the adapter under ``RUN_NAME``. Use a new ``RUN_NAME``
for each run.
