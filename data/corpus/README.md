# Corpus: ROS 2 documentation (Jazzy)

`ros2_jazzy_docs.jsonl.gz` is a plain-text snapshot of 164 pages of the ROS 2
documentation for the Jazzy distribution.

* Source: <https://docs.ros.org/en/jazzy/> (built from the `ros2/ros2_documentation`
  repository, branch `jazzy`)
* Copyright: Open Robotics and the ROS 2 documentation contributors
* Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>
* Changes made here: the HTML pages were converted to plain text; navigation,
  version banners, images and HTML comments were removed; the text was split
  into heading-delimited sections. No other edits were made. The material is
  provided as-is, without warranties, as stated in the licence.

`manifest.json` lists every page URL, its size and the SHA-256 of the raw HTML at
fetch time (`fetched_utc`). The page selection is the include/exclude regex list in
`configs/default.toml`. To re-fetch and compare:

```bash
ragagent fetch-corpus        # downloads raw HTML into <data_dir>/raw_html (outside the repo)
ragagent verify-corpus       # compares local raw HTML against the manifest checksums
```

The live site changes over time, so a fresh fetch can differ from this snapshot; the
reported numbers always use the committed snapshot.
