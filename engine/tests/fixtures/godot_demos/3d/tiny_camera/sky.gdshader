shader_type sky;

// A two-colour gradient sky.
uniform vec3 top_color : source_color = vec3(0.2, 0.4, 0.8);
uniform vec3 bottom_color : source_color = vec3(0.8, 0.9, 1.0);

void sky() {
	COLOR = mix(bottom_color, top_color, clamp(EYEDIR.y, 0.0, 1.0));
}
