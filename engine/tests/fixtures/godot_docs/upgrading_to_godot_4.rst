.. _doc_upgrading_to_godot_4:

Upgrading from Godot 3 to Godot 4
=================================

Should I upgrade to Godot 4?
----------------------------


Fixing the project after running the project upgrade tool
---------------------------------------------------------

After upgrading the project, you may notice that certain things don't look as
they should. Scripts will likely contain various errors as well (possibly
hundreds in large projects). This is because the project upgrade tool cannot
cater to all situations. Therefore, a large part of the upgrade process remains
manual.

Automatically renamed nodes and resources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The list below refers to nodes which were simply renamed for consistency or
clarity in Godot 4.0. The project upgrade tool renames them automatically in
your scripts.

One noteworthy set of renames is 3D nodes, which all got a ``3D`` suffix added for
consistency with their 2D counterparts. For example, ``Area`` is now ``Area3D``.

For ease of searching, this table lists all nodes and resources that were renamed
and are automatically converted, excluding the ones which only involved adding
a ``3D`` suffix to the old name:

+-----------------------------------------+-------------------------------------------+
| Old name (Godot 3.x)                    | New name (Godot 4)                        |
+=========================================+===========================================+
| AnimatedSprite                          | AnimatedSprite2D                          |
+-----------------------------------------+-------------------------------------------+
| KinematicBody                           | CharacterBody3D                           |
+-----------------------------------------+-------------------------------------------+
| KinematicBody2D                         | CharacterBody2D                           |
+-----------------------------------------+-------------------------------------------+
| GradientTexture                         | GradientTexture1D                         |
+-----------------------------------------+-------------------------------------------+
| PanoramaSky                             | Sky                                       |
+-----------------------------------------+-------------------------------------------+
| Particles                               | GPUParticles3D                            |
+-----------------------------------------+-------------------------------------------+
| Position3D                              | Marker3D                                  |
+-----------------------------------------+-------------------------------------------+
| ProceduralSky                           | Sky                                       |
+-----------------------------------------+-------------------------------------------+
| Spatial                                 | Node3D                                    |
+-----------------------------------------+-------------------------------------------+
| SpatialMaterial                         | StandardMaterial3D                        |
+-----------------------------------------+-------------------------------------------+
| Sprite                                  | Sprite2D                                  |
+-----------------------------------------+-------------------------------------------+


.. _doc_upgrading_to_godot_4_manual_rename:

Manually renaming methods, properties, signals and constants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Due to how the project upgrade tool works, not all
:abbr:`API (Application Programming Interface)` renames can be performed automatically.
The list below contains all renames that must be performed manually using the script editor.

**Methods**

- Screen and window-related methods from the :ref:`class_OS` singleton (such as
  ``OS.get_screen_size()``) were moved to the :ref:`class_DisplayServer` singleton.
  Method naming was also changed to use the
  ``DisplayServer.<object>_<get/set>_property()`` form instead. For example,
  ``OS.get_screen_size()`` becomes ``DisplayServer.screen_get_size()``.
- You may have to replace some ``instance()`` calls with ``instantiate()``. The
  converter *should* handle this automatically, but this relies on custom code that
  may not work in 100% of situations.
- AnimationNode's ``process()`` is now ``_process()``
  (note the leading underscore, which denotes a virtual method).
- AnimationPlayer's ``add_animation()`` is now ``add_animation_library()`` and now uses an :ref:`class_AnimationLibrary`.
- Array's ``empty()`` is now ``is_empty()``.
- AStar2D and AStar3D's ``get_points()`` is now ``get_points_id()``.
- CanvasItem's ``update()`` is now ``queue_redraw()``.
- SceneTree's ``change_scene()`` is now ``change_scene_to_file()``.
- Transform2D's ``xform()`` is ``mat * vec`` and ``xform_inv()`` is ``vec * mat``.


**Properties**

.. note::

    If a property is listed here, its associated getter and setter methods must
    also be renamed manually if used in the project. For example, PathFollow2D
    and PathFollow3D's ``set_offset()`` and ``get_offset()`` must be renamed to
    ``set_progress()`` and ``get_progress()`` respectively.

.. codespell:ignore-begin doubleclick

- Camera3D's ``zfar`` is now ``far``.
- InputEventWithModifiers's ``control`` is now ``ctrl_pressed``.
- Node's ``filename`` is now ``scene_file_path``.
- RectangleShape2D's ``extents`` is now ``size``
- The ``extents`` property on CSG nodes and VoxelGI will have to be replaced
  with ``size``, with the set value halved (as they're no longer half-extents).
  This also affects its setter/getter methods ``set_extents()`` and
  ``get_extents()``.
- The ``Engine.editor_hint`` property was removed in favor of the
  ``Engine.is_editor_hint()`` *method*. This is because it's read-only, and
  properties in Godot are not used for read-only values.

.. codespell:ignore-end

**Enums**

- CPUParticles2D's ``FLAG_MAX`` is now ``PARTICLE_FLAG_MAX``.

**Signals**

- CanvasItem's ``hide`` is now ``hidden``. This rename does **not** apply to the
  ``hide()`` method, only the signal.
- Tween's ``tween_all_completed`` is now ``loop_finished``.
- EditorSettings' ``changed`` is now ``settings_changed``.

**Constants**

- Color names are now uppercase and use underscores between words.
  For example, ``Color.palegreen`` is now ``Color.PALE_GREEN``.
- MainLoop's ``NOTIFICATION_WM_QUIT_REQUEST`` is now ``NOTIFICATION_WM_CLOSE_REQUEST``.

Updating shaders
~~~~~~~~~~~~~~~~

There have been some changes to shaders that aren't covered by the upgrade tool.
You will need to make some manual changes, especially if your shader uses coordinate
space transformations or a custom ``light()`` function.

The ``.shader`` file extension is no longer supported, which means you must
rename ``.shader`` files to ``.gdshader`` and update references accordingly in
scene/resource files using an external text editor.

Some notable changes you will need to perform in shaders are:

- Texture filter and repeat modes are now set on individual uniforms, rather
  than the texture files themselves.
- ``hint_albedo`` is now ``source_color``.
- ``hint_color`` is now ``source_color``.
- Particles shaders no longer use the ``vertex()`` processor function. Instead
  they use ``start()`` and ``process()``.

See :ref:`doc_shading_language` for more information.

This list is not exhaustive. If you made all the changes mentioned here and your
shader still doesn't work, try asking for help in one of the `community channels <https://godotengine.org/community/>`__.

Updating scripts to take backwards-incompatible changes into account
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some changes performed between Godot 3.x and 4 are not renames, but they still
break backwards compatibility due to different default behavior.

The most notable examples of this are:

- Lifecycle functions such as ``_ready()`` and ``_process()`` no longer
  implicitly call parent classes' functions that have the same name. Instead,
  you must use ``super()`` at the top of a lifecycle function in the child class
  so that the parent class function is called first.
- Both :ref:`class_String` and :ref:`class_StringName` are now exposed to
  GDScript. This allows for greater optimization, as StringName is specifically
  designed to be used for "constant" strings that are created once and reused
  many times. These types are not strictly equivalent to each other, which means
  ``is_same("example", &"example")`` returns ``false``. Although in most cases
  they are interchangeable (``"example" == &"example"`` returns ``true``),
  sometimes you may have to replace ``"example"`` with ``&"example"``.
- Built-in scripts that are :ref:`tool scripts <doc_running_code_in_the_editor>`
  do not get the ``tool`` keyword converted to the ``@tool`` annotation.
- ``call_group()``, ``set_group()`` and ``notify_group()`` are now immediate by
  default. If calling an expensive function, this may result in stuttering when
  used on a group containing a large number of nodes. To use deferred calls like
  before, replace ``call_group(...)`` with
  ``call_group_flags(SceneTree.GROUP_CALL_DEFERRED, ...)`` (and do the same with
  ``set_group()`` and ``notify_group()`` respectively).
- :ref:`class_AABB`'s ``has_no_surface()`` was inverted and renamed to ``has_surface()``.
- :ref:`class_AABB` and :ref:`class_Rect2`'s ``has_no_area()`` was inverted and
  renamed to ``has_area()``.
- :ref:`class_AnimatedTexture`'s ``fps`` property was replaced by ``speed_scale``,
  which works the same as AnimationPlayer's ``playback_speed`` property.
- :ref:`class_BaseButton`'s signals are now ``button_up`` and ``button_down``.
  The ``pressed`` property is now ``button_pressed``.
- :ref:`class_Camera2D`'s ``rotating`` property was replaced by
  ``ignore_rotation``, which has inverted behavior.

**Removed or replaced nodes/resources**

This lists all nodes that were replaced by another node requiring different
configuration. The setup must be done from scratch again, as the project
converter doesn't support updating existing setups:

+---------------------+-----------------------+----------------------------------------------------------------------------+
| Removed node        | Closest approximation | Comment                                                                    |
+=====================+=======================+============================================================================+
| AnimationTreePlayer | AnimationTree         | AnimationTreePlayer was deprecated since Godot 3.1.                        |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| BakedLightmap       | LightmapGI            | See :ref:`doc_using_lightmap_gi`.                                          |
+---------------------+-----------------------+                                                                            |
| BakedLightmapData   | LightmapGIData        |                                                                            |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| BitmapFont          | FontFile              | See :ref:`doc_gui_using_fonts`.                                            |
+---------------------+-----------------------+                                                                            |
| DynamicFont         | FontFile              |                                                                            |
+---------------------+-----------------------+                                                                            |
| DynamicFontData     | FontFile              |                                                                            |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| ClippedCamera       | Camera2D or Camera3D  | Camera's pyramid shape was moved to :ref:`class_Camera3D`.                 |
+---------------------+-----------------------+                                                                            |
| InterpolatedCamera  | Camera2D or Camera3D  |                                                                            |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| Navigation2D        | Node2D                | Replaced by :ref:`other 2D Navigation nodes <doc_navigation_overview_2d>`. |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| Navigation3D        | Node3D                | Replaced by :ref:`other 3D Navigation nodes <doc_navigation_overview_3d>`. |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| OpenSimplexNoise    | FastNoiseLite         | Has different parameters and more noise types such as cellular. No         |
|                     |                       | support for 4D noise as it's absent from the FastNoiseLite library.        |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| ToolButton          | Button                | ToolButton was Button with the **Flat** property enabled by default.       |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| YSort               | Node2D or Control     | CanvasItem has a new **Y Sort Enabled** property in 4.0.                   |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| ProximityGroup      | Node3D                | :ref:`class_VisibleOnScreenNotifier3D` can act as a replacement.           |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| Portal              | Node3D                | Portal and room occlusion culling was replaced by raster                   |
|                     |                       | :ref:`occlusion culling <doc_occlusion_culling>`                           |
|                     |                       | (OccluderInstance3D node), which requires a different setup process.       |
+---------------------+-----------------------+                                                                            |
| Room                | Node3D                |                                                                            |
+---------------------+-----------------------+                                                                            |
| RoomManager         | Node3D                |                                                                            |
+---------------------+-----------------------+                                                                            |
| RoomGroup           | Node3D                |                                                                            |
+---------------------+-----------------------+----------------------------------------------------------------------------+
| Occluder            | Node3D                | Geometry occlusion culling was replaced by raster                          |
|                     |                       | :ref:`occlusion culling <doc_occlusion_culling>`                           |
|                     |                       | (OccluderInstance3D node), which requires a different setup process.       |
+---------------------+-----------------------+                                                                            |
| OccluderShapeSphere | Resource              |                                                                            |
+---------------------+-----------------------+----------------------------------------------------------------------------+

If loading an old project, the node will be replaced with its
*Closest approximation* automatically (even if not using the project upgrade tool).

**Threading changes**

:ref:`Threading <doc_using_multiple_threads>` APIs have changed in 4.0. For
example, the following code snippet in Godot 3.x must be modified to work in 4.0:

::

    # 3.x
    var start_success = new_thread.start(self, "__threaded_background_loader",
        [resource_path, thread_num]
    )

    # 4.0
    var start_success = new_thread.start(__threaded_background_loader.bind(resource_path, thread_num))

``Thread.is_active()`` is no longer used and should be converted to ``Thread.is_alive()``.

.. seealso::

    See the `changelog <https://github.com/godotengine/godot/blob/master/CHANGELOG.md>`__
