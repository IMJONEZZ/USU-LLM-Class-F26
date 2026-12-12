MCP server
==========

The Modal function ``web`` serves an MCP server over streamable HTTP at the
path ``/mcp`` of its URL. Modal proxy auth is on, so every request needs the
``Modal-Key`` and ``Modal-Secret`` headers. The server is stateless: each
request carries everything it needs, so Modal can send it to any container.

How a request flows
-------------------

::

    client
      -> Modal                      (checks the proxy auth headers)
      -> web app                    (speaks HTTP)
      -> MCP server                 (finds the tool by name)
      -> select_hardest_question    (builds prompts, asks the vLLM server)

The tool
--------

``select_hardest_question`` takes one argument, ``inputs``, which has the shape
of :class:`src.schemas.Inputs`: the candidate questions and the learner's
history.

It builds one prompt for each candidate, asks the vLLM server for the Yes and
No log probabilities, scores each candidate and picks the lowest. It returns a
dict:

``index``
    The position of the chosen question in ``candidate_questions``.

``selected_by``
    Always ``"lowest"``.

``p_selected``
    The predicted chance that the learner answers the chosen question
    correctly.

Calling it from Python
----------------------

:func:`src.client_script.call_api` does this with the ``fastmcp`` client::

    transport = StreamableHttpTransport(url=MCP_URL, headers=headers)
    async with Client(transport, timeout=300) as client:
        result = await client.call_tool(
            "select_hardest_question", {"inputs": question_input.model_dump(mode="json")}
        )
    index = result.data["index"]

The first call after a quiet period is slow, because the GPU server has to
start. See ``SCALEDOWN_WINDOW`` and ``STARTUP_TIMEOUT`` in
:mod:`src.config`.
