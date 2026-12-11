# Local data directory

The CLI reads annual sample folders such as `sample_2020/sample_orig_2020.txt` and `sample_2020/sample_perf_2020.txt` from the path passed to `--raw-dir`.

Download only the sample vintages you are authorized to use through [Freddie Mac Clarity](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset). Keep the downloaded source files on your local machine. Do not commit or redistribute Freddie Mac loan-level data. The project ignores raw and processed data directories.

Set `--raw-dir` to a directory containing one folder per vintage, or copy each annual sample folder beneath `data/raw/`. The included empirical run used the 2005, 2007–2010, 2016, 2019, 2020 and 2022 samples (450,000 loans total). The paired sample files are pipe-delimited and have no header row. The parser applies the published 31-column origination and 35-column monthly performance layouts.

The source download was authorized through the user's Clarity session. The local source and normalized row-level data are under the private workspace `work/data/freddie_mac/`, not under this project. Re-download the same sample years using your authorized Clarity account to reproduce the run. A release update can change records and should be treated as a new dataset version with new hashes and a fresh audit.
