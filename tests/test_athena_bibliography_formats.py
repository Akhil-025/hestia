"""Athena's reference parser on the reference styles real papers use (bibliography.py was 25% covered)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("fitz")
from modules.athena import bibliography as b  # noqa: E402

CASES = [
    # full-name author lists used to be returned as the title
    ("Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural Computation, 9(8):1735–1780, 1997.",
     "Long short-term memory"),
    ("Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning to align "
     "and translate. CoRR, abs/1409.0473, 2014.", "Neural machine translation by jointly learning to align and translate"),
    ("Laurens van der Maaten and Geoffrey Hinton. Visualizing data using t-SNE. JMLR, 2008.",
     "Visualizing data using t-SNE"),
    # a Title Case title must not be mistaken for authors
    ("Ross Girshick, Jeff Donahue, Trevor Darrell, and Jitendra Malik. Rich Feature Hierarchies for Accurate Object "
     "Detection and Semantic Segmentation. In CVPR, 2014.",
     "Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation"),
    # styles that already worked keep working
    ("Vaswani, A., Shazeer, N. (2017). Attention is all you need. NeurIPS.", "Attention is all you need"),
    ("J. Smith. A study of things in places. Journal of X, 2001.", "A study of things in places"),
    ('A. Author, "Quoted titles are easy," in Proc. Y, 2010.', "Quoted titles are easy"),
]


@pytest.mark.parametrize("entry,title", CASES)
def test_guess_title(entry, title):
    """Test guess title.

    Args:
        entry: The entry.
        title: Title text.
    """
    assert b.guess_title(entry) == title


def test_ids_and_years():
    """Test ids and years."""
    assert b.find_arxiv_id("CoRR, abs/1409.0473, 2014") == "1409.0473"
    assert b.find_arxiv_id("arXiv:1706.03762v5") == "1706.03762"
    assert b.find_arxiv_id("https://arxiv.org/abs/hep-th/9901001") == "hep-th/9901001"
    assert b.find_arxiv_id("pages 1409.0473 to nothing") == ""          # a bare number is not an id
    assert b.year_from_arxiv_id("1706.03762") == 2017 and b.year_from_arxiv_id("hep-th/9901001") == 1999
    assert b.find_doi("see https://doi.org/10.1109/CVPR.2016.90.") == "10.1109/cvpr.2016.90"


def test_reference_section_is_found_and_split():
    """Check that reference section is found and split."""
    paper = ("Title\nAbstract\nText [1].\nReferences\n"
             "[1] Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural Computation, 1997.\n"
             "[2] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly\n"
             "learning to align and translate. CoRR, abs/1409.0473, 2014.\n")
    refs, found = b.parse_references(paper, early_cutoff=False)
    assert found and len(refs) == 2
    assert refs[1].arxiv_id == "1409.0473" and refs[1].years == [2014]
    assert refs[1].title_guess.startswith("Neural machine translation")


def test_identity_from_filename():
    """Test identity from filename."""
    ident = b.identity_from_filename("Vaswani_2017_Attention_is_all_you_need.pdf")
    assert (ident.title, ident.year, ident.authors) == ("Attention is all you need", 2017, ["Vaswani"])
    assert b.identity_from_filename("1706.03762v5.pdf").arxiv_id == "1706.03762"
    plain = b.identity_from_filename("lecture notes week 3.pdf")
    assert plain.title == "lecture notes week 3" and plain.year is None


def test_parser_version_was_bumped_so_cached_parses_are_redone():
    """Check that parser version was bumped so cached parses are redone."""
    assert b.PARSER_VERSION >= 2
