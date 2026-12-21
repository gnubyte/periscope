.. _doc_using_transforms:

Using 3D transforms
~~~~~~~~~~~~~~~~~~~

Obtaining information
=====================

You might be thinking at this point: **"Ok, but how do I get angles from a transform?"**. The answer again is: you don't. You must do your best to stop thinking in angles.

Imagine you need to shoot a bullet in the direction your player is facing. Just use the forward axis.

.. tabs::
 .. code-tab:: gdscript GDScript

    # On RigidBody3D.

    # Keep in mind that -Z is forward.
    bullet.transform = transform
    bullet.linear_velocity = -transform.basis.z * BULLET_SPEED

 .. code-tab:: csharp

    // On RigidBody3D.

    // Keep in mind that -Z is forward.
    bullet.Transform = Transform;
    bullet.LinearVelocity = -Transform.Basis.Z * BulletSpeed;

Is the enemy looking at the player? Use the dot product for this (see the :ref:`doc_vector_math` tutorial for an explanation of the dot product):

.. tabs::
 .. code-tab:: gdscript GDScript

    # Get the direction vector from player to enemy
    var direction = enemy.transform.origin - player.transform.origin
    if direction.dot(enemy.transform.basis.z) > 0:
        enemy.im_watching_you(player)

 .. code-tab:: csharp

    // Get the direction vector from player to enemy
    Vector3 direction = enemy.Transform.Origin - player.Transform.Origin;
    if (direction.Dot(enemy.Transform.Basis.Z) > 0)
    {
