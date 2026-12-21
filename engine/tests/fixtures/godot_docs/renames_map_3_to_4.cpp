/**************************************************************************/
/*  renames_map_3_to_4.cpp                                                */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "renames_map_3_to_4.h"

#ifndef DISABLE_DEPRECATED

const char *RenamesMap3To4::gdscript_function_renames[][2] = {
	// NOTE: Commented out renames are disabled because deemed not suitable for
	// the current way the regex-based converter works.
	// When uncommenting any of those as suitable for conversion, please move it
	// to the block with other enabled conversions, ordered alphabetically, and
	// make sure to add it to the C# rename map too.

	// { "set_autowrap", "set_autowrap_mode" }, // AcceptDialog -- Breaks Label, also a cyclic rename.

	{ "set_autowrap", "set_autowrap_mode" }, // Label -- Breaks AcceptDialog.
	{ "get_reverb_bus", "set_reverb_bus_name" }, // Area3D
	{ "set_reverb_bus", "set_reverb_bus_name" }, // Area3D

	// Builtin types
	// Remember to add them to the builtin_types_excluded_functions variable, because for now these functions cannot be listed.

	// @GlobalScope
	// Remember to add them to the builtin_types_excluded_functions variable, because for now these functions cannot be listed.
	{ "deg2rad", "deg_to_rad" },
	{ "rad2deg", "rad_to_deg" },
	{ "stepify", "snapped" },

	// @GDScript
	// Remember to add them to the builtin_types_excluded_functions variable, because for now these functions cannot be listed.

	{ nullptr, nullptr },
};

const char *RenamesMap3To4::gdscript_properties_renames[][2] = {
	// NOTE: Commented out renames are disabled because deemed not suitable for
	// the current way the regex-based converter works.
	// When uncommenting any of those as suitable for conversion, please move it
	// to the block with other enabled conversions, ordered alphabetically, and
	// make sure to add it to the C# rename map too.

	// Too common words, users may use these names for variables or in comments.
	// { "zfar", "far" }, // Camera3D

	// Would need bespoke solution.

	{ "translation", "position" }, // Node3D

	{ nullptr, nullptr },
};

const char *RenamesMap3To4::builtin_types_renames[][2] = {
	{ "PoolStringArray", "PackedStringArray" },
	{ "Quat", "Quaternion" },
	{ "Transform", "Transform3D" },

	{ nullptr, nullptr },
};

const char *RenamesMap3To4::shaders_renames[][2] = {
	{ "WORLD_MATRIX", "MODEL_MATRIX" },
	{ "hint_albedo", "source_color" },
	{ nullptr, nullptr },
};

const char *RenamesMap3To4::class_renames[][2] = {
	// { "Particles", "GPUParticles3D" }, // Common word, and incompatible class.

	// Risky as fairly common words, but worth it given how ubiquitous they are.
	{ "Area", "Area3D" },
	{ "Camera", "Camera3D" },

	{ "ARVRInterfaceGDNative", "Node3D" },
	{ "ClippedCamera", "Camera3D" },

	{ "CollisionShape", "CollisionShape3D" },
	{ "GradientTexture", "GradientTexture2D" },
	{ "InterpolatedCamera", "Camera3D" },
	{ "KinematicBody", "CharacterBody3D" },
	{ "LargeTexture", "ImageTexture" },
	{ "MeshInstance", "MeshInstance3D" },
	{ "Occluder", "OccluderInstance3D" },
	{ "RayCast", "RayCast3D" },
	{ "Reference", "RefCounted" },
	{ "Spatial", "Node3D" },
	{ "TextFile", "Node3D" },
	{ "Texture", "Texture2D" }, // May break TextureRect.
	{ "VisualShaderNodeTransformMult", "VisualShaderNode" },
	{ "YSort", "Node2D" }, // CanvasItem has a new "y_sort_enabled" property.

	{ nullptr, nullptr },
};

const char *RenamesMap3To4::project_settings_renames[][2] = {
	// Project setting paths in scripts include the category, but in project.godot,
	// the category is the section delimiter, so we need to support the paths without it.
	// The project.godot remaps are defined in the project_godot_renames, keep them in sync!
	{ "display/window/size/width", "display/window/size/viewport_width" },

	{ nullptr, nullptr },
};

#endif // DISABLE_DEPRECATED
