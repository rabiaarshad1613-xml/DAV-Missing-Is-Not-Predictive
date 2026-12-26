# Data: download steps, checksums and collection summary

The raw data are not committed. Download them from the official sources and check the hashes.

## 1. Download

**UCI Diabetes 130-US Hospitals (CC BY 4.0)**

1. Open https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Click **Download** and extract the zip.
3. Put `diabetic_data.csv` and `IDS_mapping.csv` in `data/`.

**PhysioNet/CinC Challenge 2012, v1.0.0 (Open Data Commons Attribution License v1.0)**

1. Open https://physionet.org/content/challenge-2012/1.0.0/ and scroll to **Files**.
2. Download `set-a.tar.gz`, `set-b.tar.gz`, `set-c.tar.gz`, `Outcomes-a.txt`,
   `Outcomes-b.txt` and `Outcomes-c.txt` into `data/physionet2012/`.
3. Do not extract the archives; the code reads them directly.

## 2. SHA-256 checksums

| File | Bytes | SHA-256 |
|---|---|---|
| `data/diabetic_data.csv` | 19,159,383 | `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97` |
| `data/IDS_mapping.csv` | 2,547 | `f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e` |
| `data/physionet2012/set-a.tar.gz` | 6,632,372 | `8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920` |
| `data/physionet2012/set-b.tar.gz` | 6,652,690 | `b1637a2a423a8e76f8f087896cfc5fdf28f88519e1f4e874fbda69b2a64dac30` |
| `data/physionet2012/set-c.tar.gz` | 6,600,293 | `a4a56b95bcee4d50a3874fe298bf2998f2ed0dd98a676579573dc10419329ee1` |
| `data/physionet2012/Outcomes-a.txt` | 79,219 | `2613ea60ccda29f87571a7d6b09ad130858a8ccd66325bd073365925026883c2` |
| `data/physionet2012/Outcomes-b.txt` | 79,149 | `1305f29734da374a809483229a99f33a9230aa8d4fa74b1a2d6ad788136423d5` |
| `data/physionet2012/Outcomes-c.txt` | 79,191 | `0b32dcb7753c0f18f2f5fde498a28618b8879c5e527ce0dae8ad120dd7e205c9` |

Check them in PowerShell:

```powershell
Get-ChildItem data -Recurse -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
```

or on macOS / Linux: `find data -type f -exec sha256sum {} +`

## 3. Data-collection summary

| | UCI Diabetes 130-US | PhysioNet 2012 |
|---|---|---|
| Modality | Secondary, de-identified clinical database extract | Secondary, de-identified ICU records |
| Target population | Adult diabetic inpatients in the US | Adult ICU patients |
| Sampling frame | 130 participating US hospitals and networks, 1999-2008; stays of 1-14 days with laboratory tests and medications | ICU stays of at least 48 h in four unit types |
| Unit of observation | One inpatient encounter (patients repeat) | One ICU stay |
| Size | 101,766 encounters, 71,518 patients; 99,340 encounters after cleaning | 12,000 stays (three sets of 4,000) |
| Outcome | Readmission within 30 days, 11.4% | In-hospital death, 14.2% |
| Licence | CC BY 4.0 | Open Data Commons Attribution v1.0 |
| Missing-value forms | `?`, NULL / Not Mapped ID codes, tests not ordered (`None`) | `-1` code, variables never measured, ventilation recorded only as 1 |
| Main audit findings | Weight 96.9%, HbA1c 83.3%, specialty 49.1% absent; recording rates differ by race; 46.2% of rows come from repeat patients | Height hidden by `-1` in 47.7%; 5,725 implausible values; troponin names differ from the documentation (7,429 values); 2,403 rows without a variable name |
| Held-out test | 19,773 encounters, patients never in development | Set C, 4,000 stays |
| Cannot be checked | Hospital effects, time drift, readmission outside the network | Time drift, other hospitals |

More detail on the diabetes data is in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).
