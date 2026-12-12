Usage
=====

Set up
------

Install the dependencies with ``uv``::

    uv sync

Keys
----

Put these in ``.env``:

``MODAL_ID`` and ``MODAL_SECRET``
    The Modal proxy auth token. The client sends them as the ``Modal-Key`` and
    ``Modal-Secret`` headers.

``HF_TOKEN``
    Needed once, to download the base model from Hugging Face.

``VLLM_API_KEY`` lives in ``.env.vllm``. Importing ``src/modal_server.py``
creates that file with a random key when it is missing.

Data
----

The ``data/`` folder is ignored by git, except ``data/fake_data.jsonl``, which
the tests read. ``data/data.jsonl`` holds the real history.

Each line of a history file is one JSON object. These fields are used:

``status``
    ``"answered"`` or ``"skipped"``. Skipped rows are dropped.

``concept`` and ``question``
    The topic and the question text.

``options``
    A dict that maps a letter (``a`` to ``d``) to the option text.

``key`` and ``answer``
    The letter of the correct option and the letter the learner chose.

``confidence``, ``correct`` and ``ts``
    The confidence from 1 to 5, whether the answer was right, and a timestamp.

Commands
--------

These ``make`` targets wrap ``uv`` and ``modal``:

``make deploy_server``
    Deploy the Modal app: the vLLM server and the MCP server.

``make check_logs``
    Stream the logs of the deployed app.

``make stop``
    Stop the deployed app.

``make test``
    Run every test, including the ones that call the live server and need the
    keys above.

``make run_modal_function FUNC=<name>``
    Run one function of ``src/modal_server.py`` with ``modal run``. See
    :doc:`training`.

``make docs``
    Build this documentation into ``docs/_build/html``.
