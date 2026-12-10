# -*- coding: utf-8 -*-

import re


def validate_voxel_order(axcodes, dimensions=3):
    """
    Validate a set of axis codes.

    Parameters
    ----------
    axcodes : str or tuple or list
        The axis codes to validate (e.g., "LPS", ("R", "A", "S")).
    dimensions : int
        The number of dimensions of the image.

    Returns
    -------
    tuple
        A tuple of validated axis codes.

    Raises
    ------
    ValueError
        If the axis codes are invalid.
    """
    if axcodes is None:
        raise ValueError("Axis codes cannot be None.")

    axcodes = tuple(axcodes)
    if len(axcodes) != dimensions:
        raise ValueError(f"Target axis codes must be of length {dimensions}. "
                         f"Got {len(axcodes)}.")

    # Check unique are only valid axis codes
    valid_codes = {"L", "R", "A", "P", "S", "I"}
    if dimensions >= 4:
        valid_codes.update(["T", "U", "V", "W", "X", "Y", "Z"])
    for code in axcodes:
        if code not in valid_codes:
            raise ValueError(f"Invalid axis code '{code}' in target.")

    # Check no repeated axis codes (LL, RR, etc.)
    if len(set(axcodes)) != dimensions:
        raise ValueError("Target axis codes must be unique.")

    # Check L/R, A/P, S/I pairs are not both present
    pairs = [("L", "R"), ("A", "P"), ("S", "I")]
    for pair in pairs:
        if pair[0] in axcodes and pair[1] in axcodes:
            raise ValueError(f"Conflicting axis codes '{pair[0]}' and "
                             f"'{pair[1]}' in target.")
    return axcodes


def parse_voxel_order(order_str, dimensions=3):
    """
    Parse the voxel order string into a tuple of axis codes.
    """
    order_str_cleaned = order_str.replace(',', '').replace(' ', '').upper()

    if dimensions == 4 and order_str_cleaned.isalpha() and \
            len(order_str_cleaned) == 3:
        order_str_cleaned += 'T'

    if order_str_cleaned.isalpha():
        if len(order_str_cleaned) != dimensions:
            raise ValueError(f"Voxel order string must have {dimensions} "
                             f"characters.")
        return validate_voxel_order(tuple(order_str_cleaned),
                                    dimensions=dimensions)

    if order_str_cleaned.replace('-', '').isdigit():
        numeric_parts = re.findall(r'-?\d', order_str_cleaned)
        if len(numeric_parts) == 4 and dimensions != 4:
            raise ValueError("4D voxel order is only supported for 4D images.")
        if len(numeric_parts) not in [3, 4]:
            raise ValueError("Voxel order string must have 3 or 4 numbers.")

        flip_map = {'R': 'L', 'A': 'P', 'S': 'I'}
        ras_map = {1: 'R', 2: 'A', 3: 'S'}
        if dimensions == 4:
            ras_map[4] = 'T'
            if len(numeric_parts) == 4:
                if int(numeric_parts[3]) == -4:
                    raise ValueError("Flipping the 4th dimension is not "
                                     "supported.")
                if int(numeric_parts[3]) != 4:
                    raise ValueError("The 4th dimension must be 4 or -4.")

        order = []
        for part in numeric_parts:
            num = int(part)
            if abs(num) not in ras_map:
                raise ValueError(f"Invalid numeric axis '{part}' in voxel "
                                 f"order.")
            axis = ras_map[abs(num)]
            if num < 0:
                if axis not in flip_map:
                    raise ValueError(f"Axis {axis} cannot be flipped.")
                axis = flip_map[axis]
            order.append(axis)

        if dimensions == 4 and len(order) == 3:
            order.append('T')

        return validate_voxel_order(tuple(order), dimensions=dimensions)

    raise ValueError(f"Invalid voxel order format: {order_str}")
