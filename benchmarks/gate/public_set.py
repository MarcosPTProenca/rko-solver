"""Public #178 instances of the gate and their calibration, test and confirmation cohorts (#389).

Objective:
- Give every public family at least 15 pinned instances in each qualifying cohort, without
  changing the 53-instance #178 paper set.

Technical approach:
- Calibration is the #178 set for TSP and QAP and `mknap1` for MDKP.
- The TSP and QAP test and confirmation cohorts hold only instances outside the #178 set, ordered
  by size and alternated between the two cohorts.
- MDKP has no further pinned file, so `mknapcb1` is split into even (test) and odd (confirmation)
  indices, which keeps five instances of each of its three tightness ratios in both.
- Files are pinned by SHA-256 and fetched through `benchmarks.paper_set.catalog`.

Flow (pseudocode):
1. Look up the names of a family and cohort.
2. Resolve each name to its pinned source and verify or download it.

Important criteria:
- The cohorts are fixed here before any comparison and never overlap.
- The MDKP cohorts reuse instances already reported in `benchmarks/README.md`.
- No instance file is committed.

Inputs/Outputs:
- Input: family, cohort and cache directory.
- Output: `(instance name, source, index)` triples and reference values.
"""

from __future__ import annotations

from benchmarks.paper_set import catalog

TSP_DIGESTS = {
    "eil76": "74a81d109969e0e46ecc62ff9bd051bfce36b508326bfcd22168e58d03af2447",
    "pr76": "5746518c9358041835e887663ad6c8b65432ff4b21eabf69e46417b4324ddcec",
    "rat99": "f880e9afe0b655b5b0deae0b8835a5b48622172e28a1c1fc9bf70100cb97b46a",
    "rd100": "6f62863c4f5d9fe1d7226077923716b8d0ba76d58bae7eb65fdaff127c5cdf5c",
    "kroC100": "aef750b8051e011df3b0fae21f4d71273cf129bcf7f2a9b697c2406bcaec68d2",
    "kroD100": "e2297d9c40abc8341792e7b785e7a9c04ed21dfda0c667d9388888b4ba8cb52d",
    "kroE100": "de5a20663b3903407150d1798c9be517d2df2030d7a910ddc9fc3c024a5c3bb4",
    "eil101": "537eb4836839ec6e4ff02fb9ca6833fa083a398b5fbb076b05954f0cbb7053c4",
    "lin105": "8d34cafef4279bf6ab077a5c5c75bc4757a509f9cbbfd42f7e3170a5e280e1cb",
    "pr107": "e0d774d2e853fbb1a507f06e8aa83e625690edc29866268e970471ea6febf65b",
    "pr124": "88d68985ef106d22d1f71ed596dbb19d044b4ef6c848015ed42be5f36bb95f45",
    "bier127": "a4c944ca4b32fc9facd00ab664e47ebc37853f4349b971e5094cea4215ff71da",
    "ch130": "b9304715dff0085925598a51f36c24b7cf390cb991bd8262f061dd7497bd8742",
    "pr136": "15b7b21610bcc291167d380367f9e2f220a9ba1ad8216567c899e9382f9952c4",
    "pr144": "b392bffad739740403404e3c7d4d2d8918fb6bd39f585ed18c5c42b62d96c0ad",
    "kroA150": "acfeddc0cf4dd78ae69dd0c379b52b4031a4a8daa61a0cab3f46c1e3e2a616ba",
    "kroB150": "f6c573fc55f60d90573f09cee01c0c6e09eef87f1315ac8fb6cd2719a1cfd468",
    "pr152": "3448615f2e08f5f1d5a0f6114893c0c0a3e6faae426bb245b8c64a89ff4d032b",
    "u159": "1659117da1c9b76e2d63a2a622a3991660a1df655c03f31bb9b2e95f5c7e0365",
    "rat195": "8218a9ebc7b7af2044cf8a27929513eb6975e75af2a87ddae8510c6f275796a5",
    "d198": "d4383f7a91eabb83f8b1be9b4b7bf98bf15f8c87851ad99e6aa6719046d414df",
    "kroA200": "fd1f7640e823286826796bfccd103787c25f0b52e7275fae7eabf286303c0cbe",
    "kroB200": "baa5fbfda220b226623cad864e30feb180889d4fff430332667eae0e726799d2",
    "ts225": "efbb94f391a03df97fc46492e02d8756dc8a8c9fb6a98b4b74fbb6dedbc25913",
    "pr226": "06e9aa41740da7db7f5058ba4cfd0302e9fe95ebc7d769c6610407f162ba16b9",
    "gil262": "662dac76952a676c709d250b124e689ce6b85782c7c595e8b9666217aaae9b65",
    "pr264": "af8238a6cc962d77d50d4d8b3f0c9099fe972f7858994ef8cf4ccb2d31b2e6c0",
    "pr299": "5d6f56b38a570e6cb30742b5ef112026f18600828a80993c3f047d20760d976f",
    "lin318": "0de63cddb2a3ae9b10f3eaee4390ece107e2355445cdb5240db65a90eb1fe5fc",
    "rd400": "1f2543164d67d93eaea4537f3033a94fa8f14d105f3caf8a817abaddcd346693",
}

QAP_DIGESTS = {
    "nug15": "5361a1066dae3d270c0fe0aa0a9022bb2aa08d8bc9aaf25d7e9638d6f6ba3c87",
    "nug16a": "23aa562d07b69839ca9faeb0831131f1643bcdde012d195bd849b5a53b512aa6",
    "nug16b": "72b843f115287e7cc92bb7c821c36fe729facd596b4ac0ed82f119a856204423",
    "nug17": "e370b32356440d8507ec3280cf47777f97716c0d1faaa5df61453173f4f6500e",
    "nug18": "3111c02a55ce6e96989bd707f8ead3cf9426e4e154e798129c1399aa67cfd52b",
    "nug21": "a612386699b2a9d08b7a9f68a60d1c15f576db43d5707f72f8a1fa29f89b2f97",
    "nug22": "48474f85038b2f5759bd08bfd797cd6591510197111bdb4b9fa2f46cdfe5a64a",
    "nug24": "9e3d8cc73f64b1705c66a9179e619e7fb290b65b0bd516571f8c19b8d1fd7d9d",
    "nug25": "c22f07c5d170315fa92e329b1639f3843eee8711d5fd15a230d4bfeac84aaf4d",
    "nug27": "fbfffe239f15afeb729a5a71c5cbc18f413ffb8a5cf922d88a2dd8c36a2ef449",
    "nug28": "a238f7246f9cc8f54c9ea9e9c08474ecbd9934330ecdda603e099a4ebc0e2804",
    "nug30": "70d904d2b5d4e186dd97048e48140425e1d2adc3f09a9cb8d6c04ec8fe06e1e6",
    "had14": "68eb7d73218696af99c0c6134e09ce42001d3d99b720e155c5268e44e142031f",
    "had16": "4c039a75d62b240ee1cd5187fa8fec6f12f185e8a578ce27d2101429874149cd",
    "had18": "27e6f3c9a9567eda00ebfa50ca2743cad4cf3946cee3b6d191fd9883b2cac848",
    "had20": "30bba64d817d1a20925d1c36be2103a02b462e76c40a5e294101e1b277d77374",
    "chr15a": "d7d855f314f095bd8e351da13a5376cb28260aef3e4073b0b19db26f2c378836",
    "chr18a": "4cd49cca2ba221b47f874b103a256c198a8b09155f3bb67765e66a5d4c787214",
    "chr20a": "628f2fb1a8b23e018fb95724bf67f70f81e968a468eddf18398f78038bc82cd1",
    "chr22a": "45c54832a4cccb593b39a04d387fce9859af1f5ca5c274253770d3f47e978ccc",
    "tai15a": "095177269d2ec565e6d17a8e969d114c14a0d210ef646b8bc44e6588a275831a",
    "tai17a": "890b206f03c6b6dd36c6ae8202e02d0995f6eb57cc1c67805fa1b0ab089ea17f",
    "tai20a": "3d422cf82630a5a2e849e63cafc10c63618825926c386b34f7a41872ac2d63cf",
    "tai25a": "479bc43e846d2a9253fe6272e67b2df8ab93581c0c2eefd718c059b16a5f2604",
    "rou12": "9e38d96e1e4d5ec454d31be81bb05881d9a63bb9f1bcf86f070fb3e3932d4806",
    "rou15": "7558fa46aeaeb8745f2665c3072556a882aa2de2236f78f77628e0dd4ffc18c6",
    "rou20": "35c49160242837ac2dab4f8c0c12fba5bba1a0b914ca5a7b8ec22d4c535b2a64",
    "scr12": "f43d54778e16ae958ca861205b9d97f77246f8fe1390363953c4fe46a3989660",
    "scr15": "80034c7b4c2d1a662315c9fb9cb067c9fdea03d66d4d16285d5b0b6dc24e6403",
    "scr20": "c7614a4c92b46d4df85ed7e94bab74b192682be013b794db16c477402b922967",
}

TSP_OPTIMA = {
    "eil76": 538,
    "pr76": 108159,
    "rat99": 1211,
    "rd100": 7910,
    "kroC100": 20749,
    "kroD100": 21294,
    "kroE100": 22068,
    "eil101": 629,
    "lin105": 14379,
    "pr107": 44303,
    "pr124": 59030,
    "bier127": 118282,
    "ch130": 6110,
    "pr136": 96772,
    "pr144": 58537,
    "kroA150": 26524,
    "kroB150": 26130,
    "pr152": 73682,
    "u159": 42080,
    "rat195": 2323,
    "d198": 15780,
    "kroA200": 29368,
    "kroB200": 29437,
    "ts225": 126643,
    "pr226": 80369,
    "gil262": 2378,
    "pr264": 49135,
    "pr299": 48191,
    "lin318": 42029,
    "rd400": 15281,
}

QAP_REFERENCES = {
    "nug15": (1150, "optimum"),
    "nug16a": (1610, "optimum"),
    "nug16b": (1240, "optimum"),
    "nug17": (1732, "optimum"),
    "nug18": (1930, "optimum"),
    "nug21": (2438, "optimum"),
    "nug22": (3596, "optimum"),
    "nug24": (3488, "optimum"),
    "nug25": (3744, "optimum"),
    "nug27": (5234, "optimum"),
    "nug28": (5166, "optimum"),
    "nug30": (6124, "optimum"),
    "had14": (2724, "optimum"),
    "had16": (3720, "optimum"),
    "had18": (5358, "optimum"),
    "had20": (6922, "optimum"),
    "chr15a": (9896, "optimum"),
    "chr18a": (11098, "optimum"),
    "chr20a": (2192, "optimum"),
    "chr22a": (6156, "optimum"),
    "tai15a": (388214, "optimum"),
    "tai17a": (491812, "optimum"),
    "tai20a": (703482, "optimum"),
    "tai25a": (1167256, "optimum"),
    "rou12": (235528, "optimum"),
    "rou15": (354210, "optimum"),
    "rou20": (725522, "optimum"),
    "scr12": (31410, "optimum"),
    "scr15": (51140, "optimum"),
    "scr20": (110030, "optimum"),
}

COHORTS: dict[str, dict[str, tuple[str, ...]]] = {
    "tsp": {
        "calibration": tuple(catalog.TSPLIB_DIGESTS),
        "test": (
            "eil76",
            "rat99",
            "kroD100",
            "rd100",
            "lin105",
            "pr124",
            "ch130",
            "pr144",
            "kroB150",
            "u159",
            "d198",
            "kroB200",
            "pr226",
            "pr264",
            "lin318",
        ),
        "confirmation": (
            "pr76",
            "kroC100",
            "kroE100",
            "eil101",
            "pr107",
            "bier127",
            "pr136",
            "kroA150",
            "pr152",
            "rat195",
            "kroA200",
            "ts225",
            "gil262",
            "pr299",
            "rd400",
        ),
    },
    "mdkp": {
        "calibration": tuple(f"mknap1:{i}" for i in range(7)),
        "test": tuple(f"mknapcb1:{i}" for i in range(0, 30, 2)),
        "confirmation": tuple(f"mknapcb1:{i}" for i in range(1, 30, 2)),
    },
    "qap": {
        "calibration": tuple(catalog.QAP_DIGESTS),
        "test": (
            "rou12",
            "had14",
            "nug15",
            "scr15",
            "had16",
            "nug16b",
            "tai17a",
            "had18",
            "chr20a",
            "rou20",
            "tai20a",
            "chr22a",
            "nug24",
            "tai25a",
            "nug28",
        ),
        "confirmation": (
            "scr12",
            "chr15a",
            "rou15",
            "tai15a",
            "nug16a",
            "nug17",
            "chr18a",
            "nug18",
            "had20",
            "scr20",
            "nug21",
            "nug22",
            "nug25",
            "nug27",
            "nug30",
        ),
    },
}


def sources(family: str) -> dict[str, catalog.PaperSource]:
    """Map every file of a public family, old and new, to its pinned source.

    Args:
        family (str): `tsp`, `mdkp` or `qap`.

    Returns:
        dict[str, catalog.PaperSource]: Source by instance file name without `.txt`.
    """
    found = {item.name.removesuffix(".txt"): item for item in catalog.all_sources((family,))}
    extra = {"tsp": TSP_DIGESTS, "qap": QAP_DIGESTS}.get(family, {})
    mirror = catalog.TSPLIB_MIRROR if family == "tsp" else catalog.QAP_MIRROR
    folder, suffix = ("tsplib", "tsp") if family == "tsp" else ("qap", "qap")
    for name, digest in extra.items():
        found[name] = catalog.PaperSource(
            family, name, f"{folder}/{name}.{suffix}", f"{mirror}/{name}.{suffix}", digest
        )
    return found


def members(family: str, cohort: str) -> list[tuple[str, catalog.PaperSource, int]]:
    """List the instances of one public cohort.

    Args:
        family (str): `tsp`, `mdkp` or `qap`.
        cohort (str): `calibration`, `test` or `confirmation`.

    Returns:
        list[tuple[str, catalog.PaperSource, int]]: Name, source and index inside the file.
    """
    known = sources(family)
    listed: list[tuple[str, catalog.PaperSource, int]] = []
    for name in COHORTS[family][cohort]:
        stem, _, index = name.partition(":")
        listed.append((name, known[stem], int(index or 0)))
    return listed
