---
icon: lucide/map-pin
---

# ROS Bag Loading

This example loads `pose.position.x` and `pose.position.y` from the `/momo/pose` topic in a ROS 2 bag and prints the first five timestamped rows.

Download [`rec_20250825_161940.zip`](https://tore.tuhh.de/dspace-cris-server/api/core/bitstreams/a09161f2-2b94-4422-aa8a-fd6ce26a3c32/content) from the [published dataset](https://doi.org/10.15480/882.18856) (CC BY 4.0; about 3.1 GB to download and 6.8 GB extracted). Unzip the archive and run the example from the repository root:

```sh
unzip /path/to/rec_20250825_161940.zip -d /path/to/data
just examples-rosbag_loading /path/to/data/rec_20250825_161940
```
