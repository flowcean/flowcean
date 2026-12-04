#!/usr/bin/env python

import argparse
from pathlib import Path

from flowcean.polars import DataFrame, ExplodeTimeSeries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load and preview pose data from a ROS 2 bag.",
    )
    parser.add_argument("bag", type=Path, help="Extracted ROS bag directory")
    args = parser.parse_args()

    topic = "/momo/pose"
    bag = DataFrame.from_rosbag(
        args.bag,
        topics={topic: ["pose.position.x", "pose.position.y"]},
        cache=False,
    )
    poses = bag | ExplodeTimeSeries(topic)
    print(poses.observe().head(5).collect())


if __name__ == "__main__":
    main()
