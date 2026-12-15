'''Utility functions for calculating geometric quantities. These are the 
workhorses of agent interaction with immersed boundaries. Prior to 0.7, they 
were static methods of Swarm.

Created: Thurs September 19 2024

Author: Christopher Strickland

Email: cstric12@utk.edu
'''

__author__ = "Christopher Strickland"
__email__ = "cstric12@utk.edu"
__copyright__ = "Copyright 2017, Christopher Strickland"

import itertools

import numpy as np


def closest_dist_btwn_line_and_pts(startpt, endpt, pt_list):
    '''
    Given a line segment that begins at startpt and ends at endpt, and a list of 
    points (rows in pt_list), return the minimum distance between the line 
    segment and each of the points.

    Parameters
    ----------
    startpt : 1D ndarray 
        start point of line segment
    endpt : 1D ndarray
        end point of line segment
    pt_list : Nx2 or Nx3 ndarray
        list of points where each row is a different point
    '''

    seg_length_2 = np.linalg.norm(endpt - startpt)**2

    if seg_length_2 == 0:
        return np.linalg.norm(pt_list-startpt,axis=1)
    # Consider the line extending the segment: startpt + t*(endpt-startpt)
    # Find the projection of all points onto this line.
    # It falls where t = [(p-startpt).(endpt-startpt)]/|startpt-endpt|**2
    #   for the eqn x = startpt + t*(endpt-startpt)
    # We then clamp t from [0,1] to handle points outside the segment
    #   startpt,endpt
    t_list = np.maximum(0,np.minimum(1,np.dot(
        pt_list-startpt,endpt-startpt)/seg_length_2))
    # determine the projection points on the segment
    proj_pt_list = startpt + np.outer(t_list,(endpt-startpt))
    # return the distance btwn pt_list and projected points
    return np.linalg.norm(pt_list-proj_pt_list,axis=1)



def closest_dist_btwn_lines_and_pt(Q0_list, Q1_list, pt):
    '''
    Given line segments that begin at Q0 and end at Q1, and a point in space, 
    return the minimum distance between each of the line segments and the point.

    Parameters
    ----------
    Q0_list : Nx2 or Nx3 ndarray 
        start points of line segments
    Q1_list : Nx2 or Nx3 ndarray
        end points of line segments
    pt : 1D ndarray
        point in 2D or 3D space
    '''

    seg_lengths_2 = np.linalg.norm(Q1_list - Q0_list, axis=1)**2

    dist_list = np.empty(Q0_list.shape[0])

    # Wherever the segment lengths are close to zero, calculate pt distance
    z_check = seg_lengths_2 < np.finfo(float).eps * 100
    dist_list[z_check] = np.linalg.norm(Q0_list[z_check] - pt, axis=1)

    Q0 = Q0_list[~z_check]
    Q1 = Q1_list[~z_check]
    seg_lengths_2 = seg_lengths_2[~z_check]

    # For the rest, follow the same math as in closest_dist_btwn_line_and_pts
    # First, find the projection of the point onto the line and clamp to segments
    dot = ((pt-Q0)*(Q1-Q0)).sum(1)/seg_lengths_2 # dot prod of each row vec
    t_list = np.maximum(0,np.minimum(1,dot))
    # Find the point on the segments
    proj_pt_list = Q0 + np.tile(t_list,(pt.shape[0],1)).T*(Q1-Q0)
    dist_list[~z_check] = np.linalg.norm(pt-proj_pt_list,axis=1)

    return dist_list


    
def closest_dist_btwn_two_lines(a0,a1,b0_list,b1_list):
    ''' Given two 3D lines defined by numpy.array pairs (a0,a1,b0,b1)
        Return the distance of the closest points on each segment. b0 and b1 
        can be arrays of points; each successive line segment (b0,b1) will 
        be compared to the same (a0,a1).

        Acknowledgement: This code is based on an algorithm for one pair of 
        points by stackoverflow user Fnord, edited by Phil Dukhov. It has 
        been heavily altered here for our use case scenario, vectorized, and 
        its mathematical justification has been checked and documented.

        Assuming the lines formed by (a1-a0) and (b1-b0) are skew, the 
        closest points on the two lines are found using a method described 
        in docs/notes/Lines_closest_points.md

        Parameters
        ----------
        a0 : length 2 or length 3 ndarray
            start point for segment A
        a1 : length 2 or length 3 ndarray
            end point for segment A
        b0_list : Nx2 or Nx3 ndarray 
            first points in a list of line segments
        b1_list : Nx2 or Nx3 ndarray 
            second points in a list of line segments.

        Returns
        -------
        Length N ndarray of distances
    '''
    if len(b0_list.shape) == 1:
        b0_list = np.reshape(b0_list, (1,len(b0_list)))
        b1_list = np.reshape(b1_list, (1,len(b1_list)))

    # Calculate denominator
    A = a1 - a0
    B = b1_list - b0_list
    magA = np.linalg.norm(A)
    magB = np.linalg.norm(B, axis=1)

    # check for zeros
    if magA < np.finfo(float).eps * 100:
        # a segment is essentially just one point
        return closest_dist_btwn_lines_and_pt(b0_list, b1_list, a0)
    z_check_B = magB < np.finfo(float).eps * 100
    if z_check_B.any():
        # pull them out
        bz_pts = b0_list[z_check_B]
        b0 = b0_list[~z_check_B]
        b1 = b1_list[~z_check_B]
        B = B[~z_check_B]
        magB = magB[~z_check_B]
        # calculate distance between line A and these points
        bz_pts_dist = closest_dist_btwn_line_and_pts(a0, a1, bz_pts)
        if b0.size == 0:
            # nothing left to do
            return bz_pts_dist
    else:
        b0 = b0_list
        b1 = b1_list
    
    # normalized vectors in the direction of each line
    _A = A / magA
    _B = B / np.tile(magB,(a0.shape[0],1)).T
    
    if a0.shape[0] == 3:
        # 3D
        cross = np.cross(_A, _B)
        denom = np.linalg.norm(cross, axis=1)**2
    else:
        # 2D
        # get a stack of matrices [_A,_B]
        detstack = np.empty((b0.shape[0],2,2))
        detstack[:,0,:] = np.broadcast_to(_A, (b0.shape[0],2))
        detstack[:,1,:] = _B
        # get abs(det([_A,_B]))
        denom = np.linalg.det(detstack)

    # Try to catch machine zeros
    denom_bool = np.abs(denom) < np.finfo(float).eps * 100
    denom[denom_bool] = 0
    
    dist_vals = np.empty(b0.shape[0])

    zero_bool = np.logical_not(denom)
    nonzero_bool = np.logical_not(zero_bool)
    # Find intersection of skew lines and clamp to endpoints as needed.
    #   Then find distance.
    if nonzero_bool.any():
        b0nz = b0[nonzero_bool,:]
        b1nz = b1[nonzero_bool,:]
        magBnz = magB[nonzero_bool]
        _Bnz = _B[nonzero_bool,:]
        if a0.shape[0] == 3:
            # 3D
            t = (b0nz - a0)
            crossnz = cross[nonzero_bool,:]

            # detA = np.linalg.det([t, _B, cross])
            detstack = np.empty((b0nz.shape[0],3,3))
            detstack[:,0,:] = t
            detstack[:,1,:] = _Bnz
            detstack[:,2,:] = crossnz
            detA = np.linalg.det(detstack)
            # detB = np.linalg.det([t, _A, cross])
            detstack[:,1,:] = np.broadcast_to(_A, (b0nz.shape[0],3))
            detB = np.linalg.det(detstack)

            t0 = detA/denom[nonzero_bool]
            t1 = detB/denom[nonzero_bool]
        else:
            # 2D (sol via setting eqn. of two lines equal to each other)
            t = (a0 - b0nz)
            # t0 = np.linalg.det([_B, t])/denom
            detstack = np.empty((b0nz.shape[0],2,2))
            detstack[:,0,:] = _Bnz
            detstack[:,1,:] = t
            detA = np.linalg.det(detstack)
            # t1 = np.linalg.det([_A, t])/denom
            detstack[:,0,:] = np.broadcast_to(_A, (b0nz.shape[0],2))
            detB = np.linalg.det(detstack)

            t0 = detA/denom[nonzero_bool]
            t1 = detB/denom[nonzero_bool]

        # If any determinants come out close to zero, overwrite the values 
        #   calculated here in the parallel section. This should take care 
        #   of anything that the machine epsilon catch before didn't.
        detA_bool = np.abs(detA) < np.finfo(float).eps * 100
        detB_bool = np.abs(detB) < np.finfo(float).eps * 100 
        det_bool = np.logical_or(detA_bool, detB_bool)
        zero_bool[nonzero_bool] = det_bool

        # Projected closest point on line A
        pA = a0 + (np.tile(_A,(len(t0),1)) * np.tile(t0,(a0.shape[0],1)).T)
        # Projected closest point on line B
        pB = b0nz + (_Bnz * np.tile(t1,(a0.shape[0],1)).T) 

        # Clamp projections
        if len(pA.shape) == 1: # check for only one point (a0 not prev. reshaped)
            pA = np.reshape(pA, (1,len(pA)))
        pA[t0 < 0,:] = a0
        pA[t0 > magA,:] = a1
        
        pB[t1 < 0,:] = b0nz[t1 < 0]
        pB[t1 > magBnz,:] = b1nz[t1 > magBnz]
            
        # Clamp projection A
        past_A_bool = np.logical_or(t0 < 0, t0 > magA)
        if past_A_bool.any():
            # dot = np.dot(_B,(pA-b0))
            dot = (_Bnz[past_A_bool,:]*(pA[past_A_bool,:]-b0nz[past_A_bool,:])).sum(1)
            dot = np.maximum(dot, 0)
            dot = np.minimum(dot, magBnz[past_A_bool])
            pB[past_A_bool,:] = b0nz[past_A_bool,:] + (_Bnz[past_A_bool,:] 
                                                        * np.tile(dot,(a0.shape[0],1)).T)
    
        # Clamp projection B
        past_B_bool = np.logical_or(t1 < 0, t1 > magBnz)
        if past_B_bool.any():
            # dot = np.dot(_A,(pB-a0))
            dot = np.inner(_A,(pB[past_B_bool,:]-a0))
            dot = np.maximum(dot, 0)
            dot = np.minimum(dot, magA)
            pA[past_B_bool,:] = a0 + (_A * np.tile(dot,(a0.shape[0],1)).T)

        dist_vals[nonzero_bool] = np.linalg.norm(pA-pB, axis=1)


    # If lines are parallel (denom=0) test if segment projections overlap.
    # If they don't overlap then there is a closest point solution.
    # If they do overlap, there are infinite closest positions, but there 
    #   is a closest distance
    # This case happens more rarely, so treat in a for-loop
    if zero_bool.any():
        b0_zero = b0[zero_bool,:]
        b1_zero = b1[zero_bool,:]
        return_vals = np.empty(b0_zero.shape[0])

        n = 0
        for b0z, b1z in zip(b0_zero,b1_zero):

            d0 = np.inner(_A,(b0z-a0))
            d1 = np.inner(_A,(b1z-a0))
                
            # Is segment B completely "before" A?
            if d0 <= 0 and d1 <= 0:
                # Then the shortest distance is between whatever endpoint of b
                #   is closer to a0
                if np.abs(d0) < np.abs(d1):
                    return_vals[n] =  np.linalg.norm(a0-b0z)
                else:
                    return_vals[n] = np.linalg.norm(a0-b1z)
                
            # Is segment B completely "after" A?
            elif d0 >= magA and d1 >= magA:
                # Then the shortest distance is between whatever endpoint of b
                #   is closer to a1
                if np.abs(d0) < np.abs(d1):
                    return_vals[n] = np.linalg.norm(a1-b0z)
                else:
                    return_vals[n] = np.linalg.norm(a1-b1z)
                    
            # The projection of the segments overlap. Return distance between 
            #   parallel segments (closest points are not unique).
            else:
                # Translate a0 along _A until it is perpendicular to b0, then 
                #   find dist.
                return_vals[n] = np.linalg.norm(((d0*_A)+a0)-b0z)

            n += 1
        dist_vals[zero_bool] = return_vals

    # add back zeros, if any
    if z_check_B.any():
        all_dist_vals = np.empty(b0_list.shape[0])
        all_dist_vals[z_check_B] = bz_pts_dist
        all_dist_vals[~z_check_B] = dist_vals
    else:
        all_dist_vals = dist_vals

    return all_dist_vals



def seg_intersect_2D(P0, P1, Q0_list, Q1_list, get_all=False):
    '''Find the intersection between two line segments (2D objects), P and Q, 
    returning None if there isn't one or if they are parallel.

    If Q is a 2D array, loop over the rows of Q finding all intersections
    between P and each row of Q, but only return the closest intersection
    to P0 (if there is one, otherwise None)

    This works for both 2D problems and problems in which P is a 3D line 
    segment roughly lying on a plane (e.g., in cases of projection along a 
    3D triangular mesh element). The plane is described by the first two 
    vectors Q, so in this case, Q0_list and Q1_list must have at least two 
    rows. The 3D problem is robust to cases where P is not exactly in the 
    plane because the algorithm is actually checking to see if its 
    projection onto the triangle crosses any of the lines in Q. This is 
    important to deal with roundoff error.

    This algorithm uses a parametric equation approach for speed, based on
    [1]_
    
    Parameters
    ----------
    P0 : length 2 (or 3) array
        first point in line segment P
    P1 : length 2 (or 3) array
        second point in line segment P 
    Q0_list : Nx2 (Nx3) ndarray 
        first points in a list of line segments.
    Q1_list : Nx2 (Nx3) ndarray 
        second points in a list of line segments.
    get_all : bool
        Return all intersections instead of just the first one encountered 
        as one travels from P0 to P1.

    Returns
    -------
    None if there is no intersection. Otherwise:
    x : length 2 (or 3) array 
        the coordinates of the point of first intersection
    s_I : float between 0 and 1
        the fraction of the line segment traveled from P0 to P1 before
        intersection occurred
    Q0 : length 2 (or 3) array
        first endpoint of mesh segment intersected
    Q1 : length 2 (or 3) array
        second endpoint of mesh segment intersected
    idx : int or None
        index of mesh element intersected. None if only one was being tested

    References
    ----------
    .. [1] Sunday, Daniel, (2021). Practical Geometry Algorithms with C++ 
        Code, self-published: Amazon KDP.
    '''

    u = P1 - P0
    v = Q1_list - Q0_list
    w = P0 - Q0_list

    if len(P0) == 2:
        u_perp = np.array([-u[1], u[0]])
        v_perp = np.array([-v[...,1], v[...,0]]).T
    else:
        normal = np.cross(v[0],v[1])
        normal /= np.linalg.norm(normal)
        # roundoff error in only an np.dot projection can be as high as 1e-7
        assert np.isclose(np.dot(u,normal),0,atol=1e-6), "P vector not parallel to Q plane"
        u_perp = np.cross(u,normal)
        v_perp = np.cross(v,normal)


    if len(Q0_list.shape) == 1:
        # only one point in Q list
        denom = np.dot(v_perp,u)
        if denom != 0:
            s_I = np.dot(-v_perp,w)/denom
            t_I = -np.dot(u_perp,w)/denom
            if 0<=s_I<=1 and 0<=t_I<=1:
                return (P0 + s_I*u, s_I, Q0_list, Q1_list, None)
        return None

    denom_list = np.multiply(v_perp,u).sum(1) #vectorized dot product

    # We need to deal with parallel cases. With roundoff error, exact zeros
    #   are unlikely (but ruled out below). Another possibility is getting
    #   inf values, but these will not record as being between 0 and 1, and
    #   will not throw errors when compared to these values. So all should
    #   be good.
    # 
    # Non-parallel cases:
    not_par = denom_list != 0

    # All non-parallel lines in the same plane intersect at some point.
    #   Find the parametric values for both vectors at which that intersect
    #   happens. Call these s_I and t_I respectively.
    s_I_list = -np.ones_like(denom_list)
    t_I_list = -np.ones_like(denom_list)
    # Now only need to calculate s_I & t_I for non parallel cases; others
    #   will report as not intersecting automatically (as -1)
    #   (einsum is faster for vectorized dot product, but need same length,
    #   non-empty vectors)
    # In 3D, we are actually projecting u onto the plane of the triangle
    #   and doing our calculation there. So no problem about numerical
    #   error and offsets putting u above the plane.
    if np.any(not_par):
        s_I_list[not_par] = np.einsum('ij,ij->i',-v_perp[not_par],w[not_par])/denom_list[not_par]
        t_I_list[not_par] = -np.multiply(u_perp,w[not_par]).sum(1)/denom_list[not_par]

    # The length of our vectors parameterizing the lines is the same as the
    #   length of the line segment. So for the line segments to have intersected,
    #   the parameter values for their intersect must both be in the unit interval.
    intersect = np.logical_and(
                    np.logical_and(0<=s_I_list, s_I_list<=1),
                    np.logical_and(0<=t_I_list, t_I_list<=1))

    if np.any(intersect):
        if get_all:
            x = []
            for s_I in s_I_list[intersect]:
                x.append(P0+s_I*u)
            return zip(
                x, s_I_list[intersect], 
                Q0_list[intersect], Q1_list[intersect], intersect.nonzero()[0]
            )
        else:
            # find the closest intersection and return it
            Q0 = Q0_list[intersect]
            Q1 = Q1_list[intersect]
            s_I = s_I_list[intersect].min()
            s_I_idx = s_I_list[intersect].argmin()
            return (P0 + s_I*u, s_I, Q0[s_I_idx], Q1[s_I_idx], 
                    intersect.nonzero()[0][s_I_idx])
    else:
        return None



def seg_intersect_3D_triangles(P0, P1, Q0_list, Q1_list, Q2_list, get_all=False):
    '''Find the intersection between a line segment P0 to P1 and any of the
    triangles given by Q0, Q1, Q2 where each row across the three arrays is 
    a different triangle (three points).
    Returns None if there is no intersection.

    This algorithm uses a parametric equation approach for speed, based on
    [2]_

    Parameters
    ----------
    P0 : length 3 array
        first point in line segment P
    P1 : length 3 array
        second point in line segment P 
    Q0 : Nx3 ndarray 
        first points in a list of triangles.
    Q1 : Nx3 ndarray 
        second points in a list of triangles.
    Q2 : Nx3 ndarray 
        third points in a list of triangles.
    get_all : bool
        Return all intersections instead of just the first one encountered 
        as you travel from P0 to P1.

    Returns
    -------
    None if there is no intersection. Otherwise: 
    x : length 3 array 
        the coordinates of the first point of intersection
    s_I : float between 0 and 1
        the fraction of the line segment traveled from P0 before 
        intersection occurred (only if intersection occurred)
    Q0 : length 3 array
        first vertex of triangle intersected
    Q1 : length 3 array
        second vertex of triangle intersected
    Q2 : length 3 array
        third vertex of triangle intersected
    idx : int or None
        index of mesh element intersected. None if only one was being tested
    
    References
    ----------
    .. [1] Sunday, Daniel, (2021). Practical Geometry Algorithms with C++ 
        Code, self-published: Amazon KDP.
    '''

    # center around Q0 and get a vector normal to the plane
    Q1Q0_diff = Q1_list-Q0_list
    Q2Q0_diff = Q2_list-Q0_list
    n_list = np.cross(Q1Q0_diff, Q2Q0_diff)

    u = P1 - P0
    w = Q0_list - P0

    # First, determine intersections between the line segment and full planes
    s_I_list = seg_intersect_3D_plane(u, n_list, w)

    if len(Q0_list.shape) == 1:
        # only one triangle
        if s_I_list is None:
            return None
        else:
            cross_pt = P0 + s_I_list*u
            # calculate barycentric coordinates
            normal = n_list/np.linalg.norm(n_list)
            A_dbl = np.dot(n_list, normal)
            Q0Pt = cross_pt-Q0_list
            A_u_dbl = np.dot(np.cross(Q0Pt,Q2Q0_diff),normal)
            A_v_dbl = np.dot(np.cross(Q1Q0_diff,Q0Pt),normal)
            coords = np.array([A_u_dbl/A_dbl, A_v_dbl/A_dbl, 0])
            coords[2] = 1 - coords[0] - coords[1]
            # check if point is in triangle
            if np.all(coords>=0):
                return (cross_pt, s_I_list, Q0_list, Q1_list, Q2_list, None)
            else:
                return None


    # calculate barycentric coordinates for each plane intersection
    closest_int = (None, -1, None)
    intersections = []
    for n, s_I in zip(np.arange(len(s_I_list))[s_I_list!=-1], s_I_list[s_I_list!=-1]):
        # if get_all is False, we only care about the closest triangle intersection!
        # see if we need to worry about this one
        if closest_int[1] == -1 or closest_int[1] > s_I or get_all:
            cross_pt = P0 + s_I*u
            normal = n_list[n]/np.linalg.norm(n_list[n])
            A_dbl = np.dot(n_list[n], normal)
            Q0Pt = cross_pt-Q0_list[n]
            A_u_dbl = np.dot(np.cross(Q0Pt,Q2Q0_diff[n]),normal)
            A_v_dbl = np.dot(np.cross(Q1Q0_diff[n],Q0Pt),normal)
            coords = np.array([A_u_dbl/A_dbl, A_v_dbl/A_dbl, 0])
            coords[2] = 1 - coords[0] - coords[1]
            # check if point is in triangle
            if np.all(coords>=0):
                if get_all:
                    intersections.append((cross_pt, s_I, Q0_list[n], Q1_list[n], Q2_list[n], n))
                else:
                    closest_int = (cross_pt, s_I, Q0_list[n], Q1_list[n], Q2_list[n], n)
    if not get_all:
        if closest_int[0] is None:
            return None
        else:
            return closest_int
    else:
        if len(intersections) == 0:
            return None
        else:
            return intersections



def seg_intersect_3D_plane(u, n_list, w):
    '''Given a 3D line segment from P0 to P1 in 3D, determine the intersection 
    between the line segment and each plane defined by a normal vector and a 
    point Q0 in the plane. Note that Q0 is inferred here - we actually just need 
    a vector between P0 and Q0.

    Parameters
    ----------
    u : length 3 ndarray
        3D vector P1 - P0 of line segment
    n_list : Nx3 ndarray 
        normal vectors to the planes
    w : Nx3 ndarray
        Q0 - P0 vectors from first point in line segment to a point on each plane
        
    Returns
    -------
    - If there is only one plane and no intersection, None is returned
    - If there is one plane with an intersection a float in [0,1] is returned
        corresponding to the fraction of the line segment traveled from P0 
        before intersection occurred
    - If there are multiple planes, a length N array of floats is returned.
        -1 is coded to mean that the line segment did not intersect with that 
        plane. Otherwise, the faction of the line segment traveled from P0 
        before intersection occurred with that plane is recorded

    References
    ----------
    .. [1] Sunday, Daniel, (2021). Practical Geometry Algorithms with C++ 
        Code, self-published: Amazon KDP.
    '''

    # At intersection, w + su is perpendicular to n

    ##### Only one Q plane case #####
    if len(w.shape) == 1:
        # only one plane
        denom = np.dot(n_list,u)
        if denom != 0:
            s_I = np.dot(n_list,w)/denom
            if 0<=s_I<=1:
                # line segment crosses full plane
                return s_I
        return None

    ##### Multiple planes #####
    denom_list = np.multiply(n_list,u).sum(1) #vectorized dot product

    # record non-parallel cases
    not_par = denom_list != 0

    # default is not intersecting (coded as -1)
    s_I_list = -np.ones_like(denom_list)
    
    # get intersection parameters
    #   (einsum is faster for vectorized dot product, but need same length vectors)
    if np.any(not_par):
        s_I_list[not_par] = np.einsum('ij,ij->i',n_list[not_par],w[not_par])/denom_list[not_par]
    # test for intersection of line segment with full plane.
    #   Reset s_I_list to -1 for all non-intersecting cases.
    s_I_list[np.logical_or(s_I_list<0, s_I_list>1)] = -1
    # plane_int = np.logical_and(0<=s_I_list, s_I_list<=1)

    return s_I_list
        


def mesh_between(A, B, t):
    '''The mesh a fraction t of the way from mesh A to mesh B, (1-t)*A + t*B,
    with each coordinate that is equal in A and B returned exactly. A vertex
    exactly on a domain wall in both stays exactly on it.'''
    return np.where(A == B, A, (1-t)*A + t*B)



def _stable_quadratic_roots(A, B, C, desc):
    '''Both roots of At^2 + Bt + C = 0, given its discriminant desc >= 0 and
    A != 0. Takes scalars, or arrays of equal shape.
    '''
    # q adds sqrt(desc) to B with B's own sign, so it never subtracts nearly
    #   equal numbers. q/A is the root of larger magnitude, and C/q the other,
    #   since the product of the roots is C/A. That keeps the small root
    #   accurate when |4AC| is tiny next to B**2, as it is for a contact near
    #   t = 0. q is zero only for B = 0 and desc = 0, which forces C = 0: a
    #   double root at 0.
    q = -0.5*(B + np.copysign(np.sqrt(desc), B))
    if np.ndim(q) == 0:
        return q/A, (C/q if q != 0 else 0.0)
    t_small = np.zeros_like(q)
    np.divide(C, q, out=t_small, where=q != 0)
    return q/A, t_small


def seg_intersect_2D_multilinear_poly(P0, P1, Q0, Q1, Q2, Q3, get_all=False):
    '''Find the first intersection between a 2D line segment from P0 (t=0) to 
    P1 (t=1) and the manifolds (multilinear polynomials) created by linear 
    interpolation of the line segments from Q0_list and Q1_list (t=0) to Q2_list 
    and Q3_list (t=1). All arguments are assumed to be given as 2D spatial
    points or a list of spatial points in the case of the Q parameters.

    The mathematics behind this function are given in 
    docs/notes/Intersection_w_multilinear_polynomial.md
    
    Parameters
    ----------
    P0 : length 2 array
        first point in line segment P
    P1 : length 2 array
        second point in line segment P 
    Q0 : Nx2 ndarray 
        first points in a list of 2D mesh elements at starting time.
    Q1 : Nx2 ndarray 
        second points in a list of 2D mesh elements at starting time.
    Q2 : Nx2 ndarray 
        first points in a list of 2D mesh elements at ending time.
    Q3 : Nx2 ndarray
        second points in a list of 2D mesh elements at ending time.
    get_all : bool
        Return all intersections instead of just the first one encountered 
        as you travel from P0 to P1. This will be delivered as a list of tuples 
        with the below information for each intersection

    Returns
    -------
    None if there is no intersection. Otherwise: 
    x : length 2 array 
        the (x,y) coordinates of the first point of intersection
    t_I : float between 0 and 1
        the fraction of the line segment traveled from P0 before 
        intersection occurred (only if intersection occurred)
    Q0_interp : length 2 array
        interpolated first point of 1D mesh element at time of intersection
    Q1_interp : length 2 array
        interpolated second point of 1D mesh element at time of intersection
    idx : int or None
        index of quadrilateral intersected. None if only one was being tested
    '''

    w = P1 - P0 # vector in the direction of the agent line segment
    v0 = Q2 - Q0 # linear interpolation vector of first element points
    v1 = Q3 - Q1 # linear interpolation vector of second element points

    # Solving for the intersection results in a quadratic in t,
    #   At^2 + Bt + C = 0. Its coefficients are formed in coordinates relative
    #   to P0, where the agent is at w*t and the element's vertices at a + v0*t
    #   and b + v1*t. C is then cross(a, b), a product of the short vectors
    #   from the agent to the element, so it stays accurate when the agent
    #   starts within roundoff of the element's line and C is near zero. In
    #   absolute coordinates C is a sum of products the size of the coordinates
    #   squared, and roundoff there decides which side of t = 0 the root falls.
    cross = lambda u, v: u[...,0]*v[...,1] - u[...,1]*v[...,0]
    a = Q0 - P0
    b = Q1 - P0
    D = b - a       # element vector at t = 0
    E = v1 - v0     # rate of change of the element vector
    F = w - v0      # agent's velocity relative to the element's first vertex
    A = cross(E, F)
    B = cross(D, F) - cross(E, a)
    C = cross(a, b)

    if len(Q0.shape) == 1:
        # Single mesh element case

        # Check for linear case
        if abs(A) < np.finfo(float).eps * 100:
            # 0 = Bt + C
            # Assume that if B == 0, no solution
            if abs(B) < np.finfo(float).eps * 100:
                return None
            else:
                t_I = -C/B
                if t_I<0 or 1<t_I:
                    return None
        else:
            desc = B**2 - 4*A*C
            if desc < 0:
                return None
            t_1, t_2 = _stable_quadratic_roots(A, B, C, desc)
            if (0<=t_1<=1) and not (0<=t_2<=1):
                t_I = t_1
            elif (0<=t_2<=1) and not (0<=t_1<=1):
                t_I = t_2
            elif (0<=t_1<=1) and (0<=t_2<=1) and t_1<=t_2:
                t_I = t_1
            elif (0<=t_1<=1) and (0<=t_2<=1) and t_1>t_2:
                t_I = t_2
            else:
                return None
        ### Take only solutions within spatial bounds of moving mesh element ###
        cross_pt = P0 + t_I*w
        first_pt = Q0 + (Q2-Q0)*t_I
        second_pt = Q1 + (Q3-Q1)*t_I
        cross_vec = cross_pt - first_pt
        elem_vec = (second_pt-first_pt)
        elem_vec_norm = np.linalg.norm(elem_vec)
        elem_vec /= elem_vec_norm # make into unit vector
        # project cross point onto element; should be within zero and 
        #   the length of the element
        proj_len = np.dot(cross_vec,elem_vec)
        if 0 <= proj_len <= elem_vec_norm:
            return (cross_pt, t_I, first_pt, second_pt, None)
        else:
            return None
    else:
        # Multiple mesh elements Q
        t_sol = -np.ones(Q0.shape[0])

        # Check for linear special case
        is_linear = np.abs(A) < np.finfo(float).eps * 100
        if is_linear.any():
            # 0 = Bt + C
            # Assume that if B == 0, no solution
            B_zero = np.abs(B) < np.finfo(float).eps * 100
            linear_sol = -C[np.logical_and(is_linear,~B_zero)]/ \
                          B[np.logical_and(is_linear,~B_zero)]
            linear_sol[linear_sol<0] = -1
            linear_sol[linear_sol>1] = -1
            t_sol[np.logical_and(is_linear,~B_zero)] = linear_sol
            A = A[~is_linear]; B = B[~is_linear]; C = C[~is_linear]

        ### Calculate and check discriminant ###

        # #  In case high accuracy is needed because of square and square-root
        # with decimal.localcontext() as ctx:
        #     ctx.prec = 35
        #     no_sol = np.full_like(A, False)
        #     t_sol_1 = []
        #     t_sol_2 = []
        #     for n in range(A.size):
        #         A_dec = decimal.Decimal(A[n]); B_dec = decimal.Decimal(B[n])
        #         C_dec = decimal.Decimal(C[n])
        #         desc_dec = B_dec**2 - 4*A_dec*C_dec
        #         no_sol[n] = desc_dec < 0
        #         if not no_sol[n]:
        #             t_sol_1.append(float((-B_dec + desc_dec.sqrt())/(2*A_dec)))
        #             t_sol_2.append(float((-B_dec - desc_dec.sqrt())/(2*A_dec)))
        # t_sol_1 = np.array(t_sol_1)
        # t_sol_2 = np.array(t_sol_2)

        desc = B**2 - 4*A*C
        no_sol = desc < 0
        has_deg2_sol = ~is_linear; has_deg2_sol[~is_linear] = ~no_sol
        A = A[~no_sol]; B = B[~no_sol]; C = C[~no_sol]

        # Get solutions
        t_sol_1, t_sol_2 = _stable_quadratic_roots(A, B, C, desc[~no_sol])
        t_sol_1_bool = np.logical_and(0<=t_sol_1,t_sol_1<=1)
        t_sol_2_bool = np.logical_and(0<=t_sol_2,t_sol_2<=1)
        t_sol_both_bool =np.logical_and(t_sol_1_bool,t_sol_2_bool)
        t_sol_c = -np.ones_like(t_sol_1)
        t_sol_c[np.logical_and(t_sol_1_bool,~t_sol_both_bool)] = \
            t_sol_1[np.logical_and(t_sol_1_bool,~t_sol_both_bool)]
        t_sol_c[np.logical_and(t_sol_2_bool,~t_sol_both_bool)] = \
            t_sol_2[np.logical_and(t_sol_2_bool,~t_sol_both_bool)]
        t_sol_c[np.logical_and(t_sol_both_bool,t_sol_1<=t_sol_2)] = \
            t_sol_1[np.logical_and(t_sol_both_bool,t_sol_1<=t_sol_2)]
        t_sol_c[np.logical_and(t_sol_both_bool,t_sol_1>t_sol_2)] = \
            t_sol_2[np.logical_and(t_sol_both_bool,t_sol_1>t_sol_2)]
        
        t_sol[has_deg2_sol] = t_sol_c

        ### Take only solutions within spatial bounds of moving mesh element ###
        closest_int = (None, -1)
        intersections = []
        for n, t_I in zip(np.arange(len(t_sol))[t_sol!=-1], t_sol[t_sol!=-1]):
            # if get_all is False, we only care about the closest intersection!
            # see if we need to worry about each one, and then record as appropriate
            if closest_int[1] == -1 or closest_int[1] > t_I or get_all:
                cross_pt = P0 + t_I*w
                # Check if intersection is within mesh element
                first_pt = Q0[n] + (Q2[n]-Q0[n])*t_I
                second_pt = Q1[n] + (Q3[n]-Q1[n])*t_I
                cross_vec = cross_pt - first_pt
                elem_vec = (second_pt-first_pt)
                elem_vec_norm = np.linalg.norm(elem_vec)
                elem_vec /= elem_vec_norm # make into unit vector
                # project cross point onto element; should be within zero and 
                #   the length of the element
                proj_len = np.dot(cross_vec,elem_vec)
                if 0 <= proj_len <= elem_vec_norm:
                    intersec = (cross_pt, t_I, first_pt, second_pt, n)
                    if get_all:
                        intersections.append(intersec)
                    else:
                        closest_int = intersec
        if not get_all:
            if closest_int[0] is None:
                return None
            else:
                return closest_int
        else:
            if len(intersections) == 0:
                return None
            else:
                return intersections



def dist_point_to_plane(P0, normal, Q0):
    '''Return the distance from the point P0 to the plane given by a
    normal vector and a point on the plane, Q0. For debugging.'''

    d = np.dot(normal, Q0)
    return np.abs(np.dot(normal,P0)-d)/np.linalg.norm(normal)



def flatten_extruded_mesh(tris, axis=2):
    '''Reduce a triangle mesh that is a straight extrusion to the 2D outline it
    was extruded from, by dropping the extrusion axis.

    A straight extrusion has its vertices at exactly two levels along ``axis``,
    and each wall triangle has a vertex directly across from another. The walls
    project onto the remaining two axes as segments, each kept once; the caps
    project to triangles and are discarded. Coordinates are copied, never
    computed, so segments that share an endpoint share it exactly.

    Parameters
    ----------
    tris : Nx3x3 ndarray
        triangles, one per row, each a 3x3 matrix whose rows are its vertices
    axis : int, default=2
        the axis the mesh was extruded along

    Returns
    -------
    Mx2x2 ndarray
        the outline's segments, each a 2x2 matrix whose rows are its endpoints

    Raises
    ------
    ValueError
        if the mesh is not a straight extrusion along ``axis``
    '''

    name = 'xyz'[axis]
    level = tris[:, :, axis]
    n_levels = len(np.unique(level))
    if n_levels != 2:
        raise ValueError(
            "its vertices lie at {} distinct {}-coordinates, where a straight "
            "extrusion along {} has exactly two".format(n_levels, name, name))

    # A cap has all three vertices on one level.
    cap = (level == level[:, :1]).all(axis=1)
    walls = np.delete(tris[~cap], axis, axis=2)
    p0, p1, p2 = walls[:, 0], walls[:, 1], walls[:, 2]
    same01 = (p0 == p1).all(axis=1)
    same12 = (p1 == p2).all(axis=1)
    same02 = (p0 == p2).all(axis=1)
    n_same = same01.astype(int) + same12 + same02
    # A wall perpendicular to the cut projects to two distinct points, so
    #   exactly one pair of its vertices coincides. None coinciding is a slanted
    #   wall; all three is a triangle with no area, which contributes nothing.
    slanted = np.count_nonzero(n_same == 0)
    if slanted:
        raise ValueError(
            "{} of its {} side triangles are not parallel to the {}-axis, so "
            "its cross-section varies along {}".format(
                slanted, len(walls), name, name))
    keep = n_same == 1
    a = p0[keep]
    b = np.where(same01[keep, None], p2[keep], p1[keep])
    if len(a) == 0:
        raise ValueError("it has no side walls, only caps")

    # Both triangles of a rectangular wall project to the same segment. Putting
    #   each segment's endpoints in lexicographic order makes the two copies
    #   identical, so np.unique removes one.
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    first = np.where(swap[:, None], b, a)
    second = np.where(swap[:, None], a, b)
    segs = np.unique(np.concatenate((first, second), axis=1), axis=0)
    return segs.reshape(-1, 2, 2)



def max_edge_length(mesh):
    '''Return the length of the longest edge of a static mesh of segments
    (Nx2x2) or triangles (Nx3x3).'''

    n = mesh.shape[1]
    return max(np.linalg.norm(mesh[:, (i+1) % n] - mesh[:, i], axis=1).max()
               for i in range(n))



def tile_mesh(mesh, L, counts):
    '''Replicate an immersed mesh across a tiled domain.

    Copies are offset by ``L[d]*i_d`` along each axis and ordered with x
    slowest and the base mesh first, so element ``t*N + e`` of the result is
    element ``e`` of copy ``t`` and ``idx % N`` recovers the base element. A
    moving mesh's copies move in phase.

    Along every tiled axis (count > 1), every vertex in every frame must lie
    strictly inside the tile, ``0 < x_d < L[d]``, so no two copies touch.

    Parameters
    ----------
    mesh : ndarray
        static segments (N,2,2), static triangles (N,3,3), or moving segments
        (T,N,2,2)
    L : sequence of float
        the tile's length along each spatial axis
    counts : sequence of int >= 1
        the number of tiles along each spatial axis

    Returns
    -------
    ndarray
        the copies concatenated along the element axis: (K*N,2,2), (K*N,3,3)
        or (T,K*N,2,2), where K is the product of counts

    Raises
    ------
    ValueError
        if counts is not one int >= 1 per axis, or if an element touches or
        crosses a tile face along a tiled axis, naming the elements and axes
    '''

    mesh = np.asarray(mesh, dtype=np.float64)
    D = mesh.shape[-1]
    L = np.asarray(L, dtype=np.float64)
    if len(L) != D or len(counts) != D:
        raise ValueError("Need one tile length and one count per spatial "
                         "axis ({}); got L={} and counts={}.".format(
                             D, list(L), tuple(counts)))
    if any(int(k) != k or k < 1 for k in counts):
        raise ValueError("Tile counts must be integers of at least 1; got "
                         "{}.".format(tuple(counts)))
    counts = tuple(int(k) for k in counts)

    # Each element's extent over all its vertices and frames. A moving mesh is
    #   interpolated linearly between frames, so the frames bound every
    #   position it takes.
    over = (0, 2) if mesh.ndim == 4 else 1
    lo = mesh.min(axis=over)
    hi = mesh.max(axis=over)
    out = (np.array(counts) > 1) & ((lo <= 0) | (hi >= L))
    bad = np.nonzero(out.any(axis=1))[0]
    if bad.size:
        names = ['{} ({})'.format(e, ', '.join('xyz'[d] for d in
                                              np.nonzero(out[e])[0]))
                 for e in bad[:10]]
        more = bad.size - len(names)
        raise ValueError(
            "Tiling the domain {} needs the immersed mesh strictly inside the "
            "domain along each tiled axis, but these elements touch or cross "
            "its boundary (along the axes shown): {}{}.".format(
                counts, ', '.join(names),
                ', and {} more'.format(more) if more else ''))

    # i*L[d] per axis, the same arithmetic as a copy placed by hand.
    copies = itertools.product(*(range(k) for k in counts))
    return np.concatenate([mesh + np.array(idx)*L for idx in copies],
                          axis=1 if mesh.ndim == 4 else 0)
