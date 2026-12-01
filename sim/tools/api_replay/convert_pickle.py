# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle, os

# Takes a python object and runs pickle.dump on all of its members
def serialize_expand(obj, prefix):
    # extract only members of the python class
    member_names = [attr for attr in dir(obj) if not callable(getattr(obj, attr)) and not attr.startswith("__")]

    # serialize each member seperately based on its name
    for member in member_names:
        pickle.dump(getattr(obj, member), open(f"{prefix}/{member}", "wb"))

# Given a python object for all its members, if a file in the given folder_path has the same name as the member, pickle.load that file and store in the python object's member
# Differences between the python object will be printed to screen.
def auto_convert(obj, folder_path):

    # Get all files in the folder
    member_files = [file for file in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, file))]

    # extract only members of the python new class
    member_names = [attr for attr in dir(obj) if not callable(getattr(obj, attr)) and not attr.startswith("__")]

    # set the base object based on the named values if they exist
    original_member_names = []
    for file in member_files:
        member = os.path.basename(file)

        # add each member we've found to orignal_member_names
        original_member_names.append(member)
        # set the attribute if we can find it
        if hasattr(obj, member):
            setattr(obj, member, pickle.load(open(file, "rb")))

    # check if original_member_names and member_names are different
    exclusively_new_members = [member for member in member_names if member not in original_member_names]

    print(f"Exclusively new members = {exclusively_new_members}")

    exclusively_old_members = [member for member in original_member_names if member not in member_names]

    print(f"Exclusively old members = {exclusively_old_members}")

    return obj