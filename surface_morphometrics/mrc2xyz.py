#! /usr/bin/env python
"""Generate a scaled point cloud xyz file from a labelled mrc map

usage: mrc2xyz input.mrc output.xyz -l label_int"""

__author__ = "Benjamin Barad"
__email__ = "benjamin.barad@gmail.com"
__license__ = "GPLv3"

import click
import mrcfile
import numpy as np
import pandas


@click.command()
@click.argument('input', type=str)
@click.argument('output', type=str)
@click.option('-l', '--label', type=int, default=1, help="Label for feature of interest")
@click.option('-a','--angstrom', type=bool, default=False, help="Scale output in angstroms (default nm)")
def click_convert(input, output, label, angstrom):
	"""Wrapper function to convert a mrc file to an xyz file with click"""
	mrc_to_xyz(input, output, label, angstrom)

def mrc_to_xyz(input, output, label, angstrom):
	"""Extract a segmented feature of interest from a mrc file and output as an xyz-formatted point cloud
	
	Arguments:
		input {str} -- Input mrc file
		output {str} -- Output xyz file
		label {int} -- Label for feature of interest
		angstrom {bool} -- Scale output in angstroms (default nm)
	"""
	mrc = mrcfile.mmap(input, mode="r+", permissive=True)
	if angstrom:
		voxel_size = mrc.voxel_size.x
		origin = mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z
	else:
		voxel_size = mrc.voxel_size.x/10. # nm
		origin = mrc.header.origin.x/10., mrc.header.origin.y/10., mrc.header.origin.z/10.
	print(voxel_size, origin)
	if mrc.voxel_size.x == 1.0:
		print(f"[WARNING] Voxel size is 1.0 angstrom for {input} - this likely means the pixel size was not set correctly in the segmentation or denoising steps.")

	data = np.where(mrc.data == label)
	if len(data[0]) == 0:
		print("No data found for label {}".format(label))
		return 1
	df = pandas.DataFrame(data={'x': data[2], 'y': data[1], 'z': data[0]})
	df = df * voxel_size + origin
	df.to_csv(output, sep=" ", index=False, header=False)
	return 0



if __name__=="__main__":
	click_convert()