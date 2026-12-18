"""Pokec: builds the network and the object texts from the SNAP files.

Source: SNAP, https://snap.stanford.edu/data/soc-Pokec.html
Raw files (download from that page):
  soc-pokec-relationships.txt.gz   friendships, one directed pair "user_id<TAB>user_id" per line
  soc-pokec-profiles.txt.gz        one profile per line, tab-separated, columns as in soc-pokec-readme.txt
License: the SNAP page and readme state no license; they ask users to cite
  L. Takac, M. Zabovsky. Data Analysis in Public Social Networks. International Scientific
  Conference and International Workshop Present Day Trends of Innovations, 2012.
The data are anonymized by the providers.

Due to privacy concerns, vectors are not released for Pokec. This script writes texts.txt.gz so
that users can compute the vectors themselves with embed_bge_m3.py (the paper's vectors were
computed this way).

Construction:
  1. Vertices are the users. User ids run from 1 to N (N = 1,632,803, the number of profiles);
     user u is vertex u - 1.
  2. Every friendship is an undirected edge of weight 1 (hop count): the directed pairs are
     symmetrized, pairs listed in both directions or more than once are kept once, self-loops are
     dropped.
  3. Every user is an object: object i = vertex i, with source id = Pokec user_id i + 1.
  4. The text of a user joins "<field>: <value>" with "; " over every profile field except
     user_id, in the column order of the readme, skipping fields that are empty or "null". Each
     value has HTML tags replaced by spaces, HTML entities unescaped, soft hyphens removed and
     whitespace runs collapsed to one space; fields that become empty are skipped. The profile
     file is read as UTF-8 with invalid bytes replaced by U+FFFD.

Outputs in <out_dir>:
  edges.tsv.gz     "# vertices: N", then "u<TAB>v" (u < v)
  objects.tsv.gz   "vertex<TAB>user_id", line i = object i
  texts.txt.gz     line i = text of object i (input to embed_bge_m3.py; not released)

usage: python pokec.py <soc-pokec-relationships.txt.gz> <soc-pokec-profiles.txt.gz> <out_dir>
Dependencies: numpy, pandas.
"""
import argparse
import gzip
import html
import os
import re

import numpy as np
import pandas as pd

import common

# Profile columns, in file order (soc-pokec-readme.txt).
COLUMNS = [
    "user_id", "public", "completion_percentage", "gender", "region", "last_login", "registration", "AGE",
    "body", "I_am_working_in_field", "spoken_languages", "hobbies", "I_most_enjoy_good_food", "pets",
    "body_type", "my_eyesight", "eye_color", "hair_color", "hair_type", "completed_level_of_education",
    "favourite_color", "relation_to_smoking", "relation_to_alcohol", "sign_in_zodiac",
    "on_pokec_i_am_looking_for", "love_is_for_me", "relation_to_casual_sex", "my_partner_should_be",
    "marital_status", "children", "relation_to_children", "I_like_movies", "I_like_watching_movie",
    "I_like_music", "I_mostly_like_listening_to_music", "the_idea_of_good_evening",
    "I_like_specialties_from_kitchen", "fun", "I_am_going_to_concerts", "my_active_sports",
    "my_passive_sports", "profession", "I_like_books", "life_style", "music", "cars", "politics",
    "relationships", "art_culture", "hobbies_interests", "science_technologies",
]
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")


def clean(value):
    """HTML tags -> space, entities unescaped, soft hyphens removed, whitespace collapsed."""
    value = html.unescape(HTML_TAG.sub(" ", value)).replace("­", "")
    return WHITESPACE.sub(" ", value).strip()


def read_profile_texts(path):
    """Returns {user_id: text} for every profile line."""
    texts = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            parts = []
            for name, value in zip(COLUMNS[1:], fields[1:]):
                if value and value != "null":
                    value = clean(value)
                    if value:
                        parts.append(f"{name}: {value}")
            user_id = int(fields[0])
            assert user_id not in texts, f"user {user_id} has two profiles"
            texts[user_id] = "; ".join(parts)
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("relationships"); ap.add_argument("profiles"); ap.add_argument("out_dir")
    a = ap.parse_args()
    common.makedirs(a.out_dir)

    texts = read_profile_texts(a.profiles)
    n = len(texts)
    assert min(texts) == 1 and max(texts) == n, "user ids are not 1..N"
    print(f"{n} profiles", flush=True)

    pairs = pd.read_csv(a.relationships, sep="\t", header=None, dtype=np.int64).to_numpy()
    assert pairs.min() >= 1 and pairs.max() <= n, "friendship with an unknown user id"
    u, v, _ = common.undirected_min(n, pairs[:, 0] - 1, pairs[:, 1] - 1, np.ones(len(pairs)))
    common.write_edges(os.path.join(a.out_dir, "edges.tsv.gz"), n, u, v)
    print(f"{len(pairs)} friendship lines -> {len(u)} undirected edges", flush=True)

    vertex = np.arange(n)
    common.write_objects(os.path.join(a.out_dir, "objects.tsv.gz"), vertex, (vertex + 1).tolist())
    with gzip.open(os.path.join(a.out_dir, "texts.txt.gz"), "wt", encoding="utf-8") as f:
        for user_id in range(1, n + 1):
            f.write(texts[user_id] + "\n")
    print(f"wrote {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
