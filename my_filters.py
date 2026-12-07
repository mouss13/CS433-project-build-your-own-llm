"""
Selection filters of our data config (project description, Section 5.3.1): keep(document, record) -> bool.
They only choose documents of the catalog; they never change the text.
"""


def _user_text(document):
    content = document["messages"][0]["content"]
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content)
    return content


def metamath_forward(document, record):
    """MetaMathQA without its backward questions (types GSM_SV and GSM_FOBAR, a third of the rows): they all ask for
    "the value of unknown variable x", and their answers start "To solve this problem, we need to determine the
    value of x, which represents ...". A model trained on them answers short questions such as "What is 62 minus 3?"
    with that template and an invented story (150 of the 200 arithmetic answers of the first SFT pass)."""
    return "unknown variable" not in _user_text(document)
