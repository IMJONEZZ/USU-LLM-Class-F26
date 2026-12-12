Optimized Learning
==================

This project picks the next question to show a learner. A fine-tuned language
model reads the learner's answer history and predicts, for each candidate
question, whether they would answer it correctly. The server returns the
candidate with the lowest predicted chance.

The model runs on Modal. An MCP server exposes the choice as one tool,
``select_hardest_question``.

.. toctree::
   :maxdepth: 2

   usage
   mcp
   training
   api
