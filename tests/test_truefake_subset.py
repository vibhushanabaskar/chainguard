import csv
import io
import json
import tarfile

from scripts.truefake_paired_subset import (build_shared_index, common_suffix, extract_pairs, match_member,
                                            split_name)


def _tar(path, members):
    with tarfile.open(path, 'w:gz') as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return str(path)


def _setup(tmp_path):
    # two generators use the same file names: folders must disambiguate
    pre_flux = [(f'PreSocial/Fake/FLUX.1/animals/{i}.png', bytes([i]) * 100) for i in range(10)]
    pre_sdxl = [(f'PreSocial/Fake/SDXL/animals/{i}.png', bytes([i]) * 50) for i in range(10)]
    shared = {}
    for plat in ('facebook', 'telegram', 'twitter'):
        top = plat.capitalize()
        mem = [(f'{top}/Fake/FLUX.1/animals/{i}.jpg', b'x') for i in range(0, 10, 2)]   # 5 of 10 shared
        mem += [(f'{top}/Fake/SDXL/animals/{i}.jpg', b'y') for i in range(5)]
        mem += [(f'{top}/readme.txt', b'not an image')]
        shared[plat] = _tar(tmp_path / f'{top}.tar.gz', mem)
    return _tar(tmp_path / 'flux.tar.gz', pre_flux), _tar(tmp_path / 'sdxl.tar.gz', pre_sdxl), shared


def test_split_and_suffix():
    assert split_name('A/Fake/FLUX.1/x/12.PNG') == ('12', ('a', 'fake', 'flux.1', 'x'))
    assert common_suffix(('presocial', 'fake', 'flux.1'), ('facebook', 'fake', 'flux.1')) == 2
    assert common_suffix(('a',), ('b',)) == 0


def test_matching_uses_folders(tmp_path):
    _, _, shared = _setup(tmp_path)
    index = build_shared_index(shared, tmp_path / 'idx.json.gz')
    pairs, status = match_member('PreSocial/Fake/FLUX.1/animals/2.png', index)
    assert status == 'ok' and set(pairs) == {'facebook', 'telegram', 'twitter'}
    assert pairs['telegram'][0] == 'Telegram/Fake/FLUX.1/animals/2.jpg'
    assert match_member('PreSocial/Fake/FLUX.1/animals/3.png', index)[0] == {}      # 3 not shared for FLUX
    assert match_member('PreSocial/Fake/FLUX.1/animals/99.png', index)[1] == 'no_stem'
    # folder names that don't line up -> no match, never a wrong pair
    assert match_member('Other/Gen/x/2.png', index) == ({}, 'no_match')
    assert (tmp_path / 'idx.json.gz').exists()


def test_extract_writes_shards_manifest_and_resumes(tmp_path):
    flux, sdxl, shared = _setup(tmp_path)
    index = build_shared_index(shared)
    out = tmp_path / 'out'
    r = extract_pairs(flux, 'FLUX.1', index, tmp_path / 'local', out, max_shard_bytes=1300)
    assert r['kept'] == 5 and r['pairs'] == {'facebook': 5, 'telegram': 5, 'twitter': 5}
    assert len(r['shards']) == 3                      # 5 x (100 B + ~1 KB tar header), 2 per shard
    names = []
    for s in r['shards']:
        with tarfile.open(out / s) as tf:
            names += tf.getnames()
            assert tf.extractfile(tf.getmembers()[0]).read()[:1] in {bytes([i]) for i in range(0, 10, 2)}
    assert sorted(names) == [f'PreSocial/Fake/FLUX.1/animals/{i}.png' for i in range(0, 10, 2)]
    rows = list(csv.DictReader(open(out / 'manifest_FLUX.1.csv')))
    assert len(rows) == 5 and rows[0]['twitter_member'].startswith('Twitter/Fake/FLUX.1/')
    r2 = extract_pairs(sdxl, 'SDXL', index, tmp_path / 'local', out)
    assert r2['kept'] == 5
    # resume: finished archives are skipped and their results returned unchanged
    again = extract_pairs(flux, 'FLUX.1', index, tmp_path / 'local', out)
    assert again == json.loads((out / '_done_FLUX.1.json').read_text())
