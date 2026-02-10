#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
"""Experiment directory management utilities."""
import functools
import os
import shutil
from typing import Callable, Optional


def logging(s: str, log_path: Optional[str], print_: bool = True, log_: bool = True) -> None:
    """Log a message to both stdout and a log file."""
    if print_:
        print(s)
    if log_ and log_path is not None:
        with open(log_path, "a+") as f_log:
            f_log.write(s + "\n")


def get_logger(log_path: str, **kwargs) -> Callable:
    """Create a logging function bound to a specific log file."""
    return functools.partial(logging, log_path=log_path, **kwargs)


def create_exp_dir(dir_path: str, scripts_to_save=None, debug: bool = False) -> Callable:
    """Create an experiment directory and return a logger.

    Args:
        dir_path: Path for the experiment directory.
        scripts_to_save: Optional list of script paths to copy into the directory.
        debug: If True, skip directory creation.

    Returns:
        A logging function bound to the experiment's log.txt.
    """
    if debug:
        print("Debug Mode : no experiment dir created")
        return functools.partial(logging, log_path=None, log_=False)

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    print("Experiment dir : {}".format(dir_path))
    if scripts_to_save is not None:
        script_path = os.path.join(dir_path, "scripts")
        if not os.path.exists(script_path):
            os.makedirs(script_path)
        for script in scripts_to_save:
            dst_file = os.path.join(dir_path, "scripts", os.path.basename(script))
            shutil.copyfile(script, dst_file)

    return get_logger(log_path=os.path.join(dir_path, "log.txt"))
