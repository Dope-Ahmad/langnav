
'''
ray_results: A list of tuples (object_id, hit_fraction, hit_position, hit_normal) for 16 rays.robot_z:
 A float representing the robot's current z-coordinate.
 Your function should return a list of 16 relative height values ($z_{\text{hit}} - z_{\text{robot}}$).
 If a ray misses (object_id == -1), set its relative height to 0.0
'''

def process_heights(ray_results, robot_z):

    result = []
    for x in ray_results:
        if x[0] != -1:
            result.append(x[2][2] - robot_z)
        else:
            result.append(0)
    return result
