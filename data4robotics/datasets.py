import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import pickle
from operator import itemgetter

scene_names = ["KITCHEN_SCENE10", "KITCHEN_SCENE1", "KITCHEN_SCENE2", "KITCHEN_SCENE3", "KITCHEN_SCENE4", "KITCHEN_SCENE5", "KITCHEN_SCENE6", \
               "KITCHEN_SCENE7", "KITCHEN_SCENE8", "KITCHEN_SCENE9", "LIVING_ROOM_SCENE1", "LIVING_ROOM_SCENE2", "LIVING_ROOM_SCENE3", \
                "LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE4", "LIVING_ROOM_SCENE5", "LIVING_ROOM_SCENE6", "STUDY_SCENE1", "STUDY_SCENE2", \
                "STUDY_SCENE3", "STUDY_SCENE4", "LIBERO_OBJECT", "LIBERO_SPATIAL"]

task_names =  [
    "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it",
    "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it",
    "KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it",
    "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it",
    "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet",
    "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it",
    "KITCHEN_SCENE1_put_the_black_bowl_on_the_plate",
    "KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet",
    "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate",
    "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate",
    "KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate",
    "KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet",
    "KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle",
    "KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl",
    "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove",
    "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove",
    "KITCHEN_SCENE3_turn_on_the_stove",
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it",
    "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet",
    "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet",
    "KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet",
    "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet",
    "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack",
    "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate",
    "KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet",
    "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet",
    "KITCHEN_SCENE6_close_the_microwave",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug",
    "KITCHEN_SCENE7_open_the_microwave",
    "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate",
    "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate",
    "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove",
    "KITCHEN_SCENE8_turn_off_the_stove",
    "KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf",
    "KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet",
    "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf",
    "KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet",
    "KITCHEN_SCENE9_turn_on_the_stove",
    "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it",
    "LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket",
    "LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray",
    "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray",
    "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray",
    "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate",
    "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate",
    "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate",
    "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate",
    "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
    "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
    "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy",
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy",
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy",
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy",
    "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy",
    "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy",
    "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf",
    "STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf",
    "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf",
    "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf",

    # LIBERO OBJECT
    "LIBERO_OBJECT_pick_up_the_tomato_sauce_and_place_it_in_the_basket",
    "LIBERO_OBJECT_pick_up_the_milk_and_place_it_in_the_basket",
    "LIBERO_OBJECT_pick_up_the_butter_and_place_it_in_the_basket",
    "LIBERO_OBJECT_pick_up_the_ketchup_and_place_it_in_the_basket",
    "LIBERO_OBJECT_pick_up_the_alphabet_soup_and_place_it_in_the_basket",

    # LIBERO SPATIAL
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "LIBERO_SPATIAL_pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_demo",
    "LIBERO_SPATIAL_pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo",
]

task_idx = {    
    "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_demo.hdf5": 0,                                                        
    "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it_demo.hdf5": 1,
    "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet_demo.hdf5": 2,
    "KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5": 3,
    "KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5": 4,                  
    "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5": 5,
    "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet_demo.hdf5": 6,                                 
    "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_demo.hdf5": 7,                               
    "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it_demo.hdf5": 8,         
    "KITCHEN_SCENE1_put_the_black_bowl_on_the_plate_demo.hdf5": 9,                                                             
    "KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5": 10,                         
    "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet_demo.hdf5": 11,                               
    "KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate_demo.hdf5": 12,                     
    "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate_demo.hdf5": 13,                     
    "KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate_demo.hdf5": 14,                  
    "KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet_demo.hdf5": 15,           
    "KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle_demo.hdf5": 16,
    "KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl_demo.hdf5": 17,         
    "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove_demo.hdf5": 18,                              
    "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove_demo.hdf5": 19,                                   
    "KITCHEN_SCENE3_turn_on_the_stove_demo.hdf5": 20,                                                                          
    "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it_demo.hdf5": 21,
    "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_demo.hdf5": 22,
    "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer_demo.hdf5": 23,
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_demo.hdf5": 24,
    "KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5": 25,
    "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet_demo.hdf5": 26,
    "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack_demo.hdf5": 27,
    "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet_demo.hdf5": 28,
    "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet_demo.hdf5": 29,
    "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate_demo.hdf5": 30,
    "KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5": 31,
    "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet_demo.hdf5": 32,
    "KITCHEN_SCENE6_close_the_microwave_demo.hdf5": 33,
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug_demo.hdf5": 34,
    "KITCHEN_SCENE7_open_the_microwave_demo.hdf5": 35,
    "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate_demo.hdf5": 36,
    "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate_demo.hdf5": 37,
    "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove_demo.hdf5": 38,
    "KITCHEN_SCENE8_turn_off_the_stove_demo.hdf5": 39,
    "KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf_demo.hdf5": 40,
    "KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet_demo.hdf5": 41,
    "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf_demo.hdf5": 42,
    "KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet_demo.hdf5": 43,
    "KITCHEN_SCENE9_turn_on_the_stove_demo.hdf5": 44,
    "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it_demo.hdf5": 45,
    "LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket_demo.hdf5": 46,
    "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket_demo.hdf5": 47,
    "LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket_demo.hdf5": 48,
    "LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket_demo.hdf5": 49,
    "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket_demo.hdf5": 50,
    "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket_demo.hdf5": 51,
    "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket_demo.hdf5": 52,
    "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket_demo.hdf5": 53,
    "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket_demo.hdf5": 54,
    "LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray_demo.hdf5": 55,
    "LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray_demo.hdf5": 56,
    "LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray_demo.hdf5": 57,
    "LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray_demo.hdf5": 58,
    "LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray_demo.hdf5": 59,
    "LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray_demo.hdf5": 60,
    "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray_demo.hdf5": 61,
    "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray_demo.hdf5": 62,
    "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray_demo.hdf5": 63,
    "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray_demo.hdf5": 64,
    "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate_demo.hdf5": 65,
    "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate_demo.hdf5": 66,
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_demo.hdf5": 67,
    "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate_demo.hdf5": 68,
    "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate_demo.hdf5": 69,
    "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate_demo.hdf5": 70,
    "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate_demo.hdf5": 71,
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_demo.hdf5": 72,
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5": 73,
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5": 74,
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5": 75,
    "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5": 76,
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_demo.hdf5": 77,
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5": 78,
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5": 79,
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5": 80,
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5": 81,
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5": 82,
    "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5": 83,
    "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5": 84,
    "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5": 85,
    "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf_demo.hdf5": 86,
    "STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf_demo.hdf5": 87,
    "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf_demo.hdf5": 88,
    "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf_demo.hdf5": 89,

    # LIBERO OBJECT
    "LIBERO_OBJECT_pick_up_the_tomato_sauce_and_place_it_in_the_basket_demo.hdf5": 90,
    "LIBERO_OBJECT_pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5": 91,
    "LIBERO_OBJECT_pick_up_the_butter_and_place_it_in_the_basket_demo.hdf5": 92,
    "LIBERO_OBJECT_pick_up_the_ketchup_and_place_it_in_the_basket_demo.hdf5": 93,
    "LIBERO_OBJECT_pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5": 94,
    "pick_up_the_tomato_sauce_and_place_it_in_the_basket_demo.hdf5": 90,
    "pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5": 91,
    "pick_up_the_butter_and_place_it_in_the_basket_demo.hdf5": 92,
    "pick_up_the_ketchup_and_place_it_in_the_basket_demo.hdf5": 93,
    "pick_up_the_alphabet_soup_and_place_it_in_the_basket_demo.hdf5": 94,

    # LIBERO SPATIAL
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": 95,
    "LIBERO_SPATIAL_pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": 96,
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate_demo.hdf5": 97,
    "LIBERO_SPATIAL_pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_demo.hdf5": 98,
    "LIBERO_SPATIAL_pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5": 99,
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": 95,
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate_demo.hdf5": 96,
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate_demo.hdf5": 97,
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate_demo.hdf5": 98,
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5": 99,
}

demo_idx = {
    "demo_0": 0,
    "demo_1": 1,
    "demo_2": 2,
    "demo_3": 3,
    "demo_4": 4,
    "demo_5": 5,
    "demo_6": 6,
    "demo_7": 7,
    "demo_8": 8,
    "demo_9": 9,
    "demo_10": 10,
    "demo_11": 11,
    "demo_12": 12,
    "demo_13": 13,
    "demo_14": 14,
    "demo_15": 15,
    "demo_16": 16,
    "demo_17": 17,
    "demo_18": 18,
    "demo_19": 19,
    "demo_20": 20,
    "demo_21": 21,
    "demo_22": 22,
    "demo_23": 23,
    "demo_24": 24,
    "demo_25": 25,
    "demo_26": 26,
    "demo_27": 27,
    "demo_28": 28,
    "demo_29": 29,
    "demo_30": 30,
    "demo_31": 31,
    "demo_32": 32,
    "demo_33": 33,
    "demo_34": 34,
    "demo_35": 35,
    "demo_36": 36,
    "demo_37": 37,
    "demo_38": 38,
    "demo_39": 39,
    "demo_40": 40,
    "demo_41": 41,
    "demo_42": 42,
    "demo_43": 43,
    "demo_44": 44,
    "demo_45": 45,
    "demo_46": 46,
    "demo_47": 47,
    "demo_48": 48,
    "demo_49": 49
}


def task_to_scene_task(task_embed):
    task_id = torch.argmax(task_embed)
    scene_task_embed = torch.zeros(21).to(device=task_embed.device)
    for j in range(len(scene_names)):
        if scene_names[j] in task_names[task_id]:
            scene_task_embed[j] = 1
            return scene_task_embed
        
def task_to_rand_scene_task(task_id):
    scene_idx = -1
    for i in range(len(scene_names)):
        if (scene_names[i] + '_') in task_names[task_id]: 
            scene_idx = i
            break
    task_idx = []
    for i in range(len(task_names)):
        if (scene_names[scene_idx] + '_') in task_names[i]: 
            task_idx.append(i)
    rand_task_id = np.random.choice(task_idx)
    return rand_task_id





class HistoryDataset:
    def __init__(self, max_hist_len=100, batch_size=32, random_len=True, max_traj_len=400, spatialobject=False, 
                 imfeat=False, imfeat_proj_dim=-1):
        self.max_hist_len = max_hist_len
        self.batch_size = batch_size
        if imfeat:
            if imfeat_proj_dim > 0:
                self.state_dim = imfeat_proj_dim
            else:
                self.state_dim = 512
        else:
            self.state_dim = 9
        self.random_len = random_len
        self.imfeat = imfeat
        if spatialobject:
            if imfeat:
                with open('../../../data_buffers/all_imfeat_libero_spatialobject90-bc_spatialobject90_scenetask.pkl', 'rb') as f:
                    self.all_states = pickle.load(f)
                with open('../../../data_buffers/all_imfeat_traj_libero_spatialobject90-bc_spatialobject90_scenetask.pkl', 'rb') as f:
                    self.all_traj_dict = pickle.load(f)
            else:
                with open('../../../data_buffers/all_states_spatialobject90.pkl', 'rb') as f:
                    self.all_states = pickle.load(f)
                with open('../../../data_buffers/all_traj_spatialobject90.pkl', 'rb') as f:
                    self.all_traj_dict = pickle.load(f)
            self.num_tasks = 100
            if imfeat_proj_dim > 0:
                self.project_imfeat(imfeat_proj_dim)
        else:
            with open('../../../../diffusion-policy-libero/data_buffers/all_states_libero.pkl', 'rb') as f:
                self.all_states = pickle.load(f)
            with open('../../../../diffusion-policy-libero/data_buffers/all_traj_libero.pkl', 'rb') as f:
                self.all_traj_dict = pickle.load(f)
            self.num_tasks = 90
        self.state_mean = np.mean(self.all_states, axis=0)
        if imfeat:
            self.state_std = np.ones(self.state_dim)
        else:
            self.state_std = np.std(self.all_states, axis=0)
        self.all_states = (self.all_states - self.state_mean) / self.state_std

        self.max_traj_len = max_traj_len
        self.all_traj = torch.zeros(self.num_tasks, 50, 1200, self.state_dim)
        self.traj_len = torch.zeros(self.num_tasks, 50)

        for k in self.all_traj_dict.keys():
            for demo_k in self.all_traj_dict[k].keys():
                # self.all_traj[k][demo_k] = torch.tensor((self.all_traj_dict[k][demo_k] - self.state_mean) / self.state_std, dtype=torch.float32)
                self.all_traj[task_idx[k], demo_idx[demo_k], 0:len(self.all_traj_dict[k][demo_k])] = torch.tensor((self.all_traj_dict[k][demo_k] - self.state_mean) / self.state_std, dtype=torch.float32)
                self.traj_len[task_idx[k], demo_idx[demo_k]] = len(self.all_traj_dict[k][demo_k])
        self.state_mean = torch.tensor(self.state_mean, dtype=torch.float32)
        self.state_std = torch.tensor(self.state_std, dtype=torch.float32)
        self.all_states = torch.tensor(self.all_states, dtype=torch.float32)

        self.scene_mapping = np.zeros((self.num_tasks, self.num_tasks))
        self.scene_mapping_len = np.zeros(self.num_tasks)
        # for i in range(len(task_names)):
        for i in range(self.num_tasks):
            scene_i = None
            if i < 90:
                for j in range(len(scene_names)):
                    if (scene_names[j] + '_') in task_names[i]:
                        scene_i = scene_names[j] + '_'
                        break
                idx = 0
                for j in range(len(task_names)):
                    if scene_i in task_names[j]:
                        self.scene_mapping[i,idx] = task_idx[task_names[j] + "_demo.hdf5"]
                        idx += 1
                self.scene_mapping_len[i] = idx
            elif i < 95:
                for j in range(5):
                    self.scene_mapping[i,j] = 90 + j
                self.scene_mapping_len[i] = 5
            elif i < 100:
                for j in range(5):
                    self.scene_mapping[i,j] = 95 + j
                self.scene_mapping_len[i] = 5

    def project_imfeat(self, proj_dim):
        with open('../../../data_buffers/imfeat_proj_libero_spatialobject90-bc_spatialobject90_scenetask.pkl', 'rb') as f:
            projection_mat = pickle.load(f)
        projection_mat = projection_mat[:,0:proj_dim]
        self.all_states = np.matmul(self.all_states, projection_mat)
        for k in self.all_traj_dict.keys():
            for demo_k in self.all_traj_dict[k].keys():
                self.all_traj_dict[k][demo_k] = np.matmul(self.all_traj_dict[k][demo_k], projection_mat)

    def get_new_scene_idx(self, data_idx, random_scene=False):
        if random_scene:
            idx_scene = np.random.randint(0, len(scene_names), len(data_idx[0]))
            idx_demo = np.random.randint(0, 50, len(data_idx[1]))
            return idx_scene, idx_demo
        idx_rand = np.random.rand(len(data_idx[0]))
        idx_scene = np.multiply(idx_rand, self.scene_mapping_len[data_idx[0]]).astype(int)
        idx_scene = self.scene_mapping[data_idx[0], idx_scene]
        idx_demo = np.random.randint(0, 50, len(data_idx[1]))
        return idx_scene, idx_demo

    def get_future(self, idx, randomize_future_len=False):
        traj_idx = np.outer(idx[0], np.ones(self.max_traj_len))
        demo_idx = np.outer(idx[1], np.ones(self.max_traj_len))
        t_idx = np.outer(idx[2], np.ones(self.max_traj_len)) + np.outer(np.ones(len(idx[2])), np.linspace(0, self.max_traj_len-1, self.max_traj_len)).astype(int)
        future = self.all_traj[traj_idx, demo_idx, t_idx]
        future_len = self.traj_len[idx[0], idx[1]] - idx[2]
        future_len[future_len > self.max_traj_len] = self.max_traj_len
        if randomize_future_len:
            future_len = torch.multiply(future_len, torch.rand(future_len.shape)).to(dtype=torch.long)
        return future, future_len

    def get_history(self, batch_size=None, history_data_type='random', data_idx=None):
        if batch_size is None:
            batch_size = self.batch_size
        if self.random_len:
            hist_len = np.random.randint(1, self.max_hist_len, size=batch_size)
        else:
            hist_len = self.max_hist_len*np.ones(batch_size)
        if history_data_type == 'random':
            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)
        elif history_data_type == 'all':
            hist_type = np.random.randint(0, 3, size=batch_size)
            # hist_type[np.logical_and(data_idx[2]==0, hist_type==1)] = 0

            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)

            traj_idx = np.outer(data_idx[0], np.ones(self.max_hist_len))
            demo_idx = np.outer(data_idx[1], np.ones(self.max_hist_len))
            # idx_rand = np.random.rand(batch_size, self.max_hist_len)
            # t_idx = np.multiply(idx_rand, np.outer(data_idx[2], np.ones(self.max_hist_len))).astype(int)
            # hist_traj = self.all_traj[traj_idx, demo_idx, t_idx]
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
            hist_traj_all = self.all_traj[traj_idx, demo_idx, t_idx]

            scene_idx, demo_idx = self.get_new_scene_idx(data_idx)
            traj_idx = np.outer(scene_idx, np.ones(self.max_hist_len))
            demo_idx = np.outer(demo_idx, np.ones(self.max_hist_len))
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
            hist_scene = self.all_traj[traj_idx, demo_idx, t_idx]

            hist[np.nonzero(hist_type == 1)[0]] = hist_scene[np.nonzero(hist_type == 1)[0]]
            hist[np.nonzero(hist_type == 2)[0]] = hist_traj_all[np.nonzero(hist_type == 2)[0]]
        elif history_data_type == 'scene':
            scene_idx, demo_idx = self.get_new_scene_idx(data_idx)
            traj_idx = np.outer(scene_idx, np.ones(self.max_hist_len))
            demo_idx = np.outer(demo_idx, np.ones(self.max_hist_len))
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
            hist = self.all_traj[traj_idx, demo_idx, t_idx]
        elif history_data_type == 'random_scene':
            hist_type = np.random.randint(0, 2, size=batch_size)
            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)

            scene_idx, demo_idx = self.get_new_scene_idx(data_idx)
            traj_idx = np.outer(scene_idx, np.ones(self.max_hist_len))
            demo_idx = np.outer(demo_idx, np.ones(self.max_hist_len))
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
            hist_scene = self.all_traj[traj_idx, demo_idx, t_idx]
            hist[np.nonzero(hist_type == 1)[0]] = hist_scene[np.nonzero(hist_type == 1)[0]]
        elif history_data_type == 'random_randscene':
            hist_type = np.random.randint(0, 2, size=batch_size)
            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)

            scene_idx, demo_idx = self.get_new_scene_idx(data_idx, random_scene=True)
            traj_idx = np.outer(scene_idx, np.ones(self.max_hist_len))
            demo_idx = np.outer(demo_idx, np.ones(self.max_hist_len))
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
            hist_scene = self.all_traj[traj_idx, demo_idx, t_idx]
            hist[np.nonzero(hist_type == 1)[0]] = hist_scene[np.nonzero(hist_type == 1)[0]]
        elif history_data_type == 'multiscene':
            max_num_scenes = 4
            number_of_types = np.random.randint(1, max_num_scenes+1, size=batch_size)
            type_len = (1 / number_of_types * self.max_hist_len).astype(int)
            # generate a matrix of size batch_size x max_hist_len where each row is 0 to self.max_hist_len - 1
            hist_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1))
            # shuffle each row without using a for loop
            # generate a matrix where each row is a random shuffle of the matrix number_of_types
            random_indices = np.argsort(np.random.rand(batch_size, self.max_hist_len), axis=1)
            shuffled_hist_idx = np.take_along_axis(hist_idx, random_indices, axis=1)
            hist = torch.zeros(batch_size, self.max_hist_len, self.state_dim)
            updated_idx = torch.zeros(batch_size, self.max_hist_len, self.state_dim)
            all_ones = torch.ones(batch_size, self.max_hist_len, self.state_dim)
            for i in range(max_num_scenes):
                update_hist = (i < number_of_types)
                update_idx = np.nonzero(update_hist)[0]
                step_idx_start = type_len * i
                step_idx_stop = type_len * (i + 1)
                step_idx_stop[number_of_types == i + 1] = self.max_hist_len
                update_type = np.random.randint(1, 4, size=update_hist.sum())

                rand_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
                rand_hist = self.all_states[rand_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)
                scene_idx, demo_idx = self.get_new_scene_idx(data_idx)
                traj_idx = np.outer(scene_idx, np.ones(self.max_hist_len))
                demo_idx = np.outer(demo_idx, np.ones(self.max_hist_len))
                idx_rand = np.random.rand(batch_size, self.max_hist_len)
                t_idx = np.multiply(idx_rand, self.traj_len[traj_idx, demo_idx].cpu().numpy()).astype(int)
                scene_hist = self.all_traj[traj_idx, demo_idx, t_idx]
                
                on_idx = torch.tensor(np.tile(np.arange(self.max_hist_len), (batch_size, 1)) >= step_idx_start[:,None]).to(dtype=torch.long)
                on_idx = torch.multiply(on_idx, torch.tensor(np.tile(np.arange(self.max_hist_len), (batch_size, 1)) < step_idx_stop[:,None]).to(dtype=torch.long))
                on_idx = on_idx[:,:,None].repeat(1, 1, self.state_dim)
                hist[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(rand_hist[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                hist[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(scene_hist[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(all_ones[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(all_ones[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
            b_idx = np.outer(np.arange(batch_size), np.ones(self.max_hist_len)).astype(int)
            t_idx = np.outer(np.ones(batch_size), np.arange(self.max_hist_len)).astype(int)
            hist[b_idx,t_idx,:] = hist[b_idx,shuffled_hist_idx,:]
        return hist, hist_len
    
    def normalize_data(self, data):
        return (data - self.state_mean) / self.state_std
    
    def unnormalize_data(self, data):
        return (torch.tensor(self.state_std).to(device=data.device) * data + torch.tensor(self.state_mean).to(device=data.device))

   


class HistoryDatasetBridge:
    def __init__(self, max_hist_len=100, batch_size=32, random_len=True, max_traj_len=400, spatialobject=False,     
                 imfeat=False, imfeat_proj_dim=-1, dtype=torch.float32):
        self.max_hist_len = max_hist_len
        self.batch_size = batch_size
        if imfeat:
            if imfeat_proj_dim > 0:
                self.state_dim = imfeat_proj_dim
            else:
                self.state_dim = 512
        else:
            self.state_dim = 7
        self.random_len = random_len
        self.imfeat = imfeat
        self.dtype = dtype

        if imfeat:
            with open('../../../data_buffers/bridge_imfeat-bc_noproprio.pkl', 'rb') as f:
                self.all_states = pickle.load(f)
            with open('../../../data_buffers/bridge_imfeat_traj-bc_noproprio.pkl', 'rb') as f:
                all_traj = pickle.load(f)
                self.all_traj = all_traj[0]
                self.all_traj_key_map = all_traj[1]
            if imfeat_proj_dim > 0:
                self.project_imfeat(imfeat_proj_dim)
        else:
            with open('../../../data_buffers/bridge_v2_proprio.pkl', 'rb') as f:
                states = pickle.load(f)
            self.all_states = states[1]            
        
        self.state_mean = torch.tensor(np.mean(self.all_states, axis=0), dtype=dtype)
        self.state_std = torch.tensor(np.std(self.all_states, axis=0), dtype=dtype)
        self.state_mean = torch.zeros_like(self.state_mean)
        self.state_std = torch.ones_like(self.state_std)
        self.all_states = (torch.tensor(self.all_states, dtype=dtype) - self.state_mean) / self.state_std
        if imfeat:
            self.max_traj_len = 0
            self.traj_len = torch.zeros(len(self.all_traj))
            for i in range(len(self.all_traj)):
                if len(self.all_traj[i]) > self.max_traj_len:
                    self.max_traj_len = len(self.all_traj[i])
            all_traj_uniform = torch.zeros(len(self.all_traj), 2*self.max_traj_len, self.state_dim).to(dtype=dtype)
            for i in range(len(self.all_traj)):
                self.traj_len[i] = len(self.all_traj[i])
                all_traj_uniform[i, 0:len(self.all_traj[i])] = (torch.tensor(self.all_traj[i], dtype=dtype) - self.state_mean) / self.state_std
            self.all_traj = all_traj_uniform
            self.num_traj = len(self.all_traj)
        else:
            traj = states[0]
            self.all_traj = torch.zeros(len(traj), 200, self.state_dim).to(dtype=dtype)
            self.traj_len = torch.zeros(len(traj))
            self.num_traj = len(traj)
            for i in range(len(self.all_traj)):
                self.traj_len[i] = len(traj[i])
                assert len(traj[i]) <= 200
                self.all_traj[i,0:len(traj[i])] = (torch.tensor(traj[i][:,0], dtype=dtype) - self.state_mean) / self.state_std

    def project_imfeat(self, proj_dim):
        with open('../../../data_buffers/imfeat_proj_bridge-bc_noproprio.pkl', 'rb') as f:
            projection_mat = pickle.load(f)
        projection_mat = projection_mat[:,0:proj_dim]
        self.all_states = np.matmul(self.all_states, projection_mat)
        for i in range(len(self.all_traj)):
            self.all_traj[i] = np.matmul(self.all_traj[i], projection_mat)

    # def get_future(self, frame_keys, randomize_future_len=False):
    #     traj_idx = itemgetter(*frame_keys[0])(self.all_traj_key_map)
    #     traj_idx = np.outer(traj_idx, np.ones(self.max_traj_len))
    #     t_idx = frame_keys[1]
    #     t_idx = np.outer(t_idx, np.ones(self.max_traj_len)) + np.outer(np.ones(len(t_idx)), np.linspace(0, self.max_traj_len-1, self.max_traj_len)).astype(int)
    #     future = self.all_traj[traj_idx, t_idx]
    #     future_len = frame_keys[2]
    #     # future_len[future_len > self.max_traj_len] = self.max_traj_len
    #     return future, future_len
    def get_future(self, batch_size):
        traj_idx = np.random.randint(0, self.num_traj, batch_size)
        t_idx = np.random.rand(batch_size)
        t_idx = np.multiply(t_idx, self.traj_len[traj_idx].cpu().numpy()).astype(int)
        proprio = self.all_traj[traj_idx, t_idx]
        idx = t_idx[:,None] + np.arange(100)
        future = self.all_traj[np.outer(traj_idx, np.ones(100).astype(int)), idx]
        future_len = self.traj_len[traj_idx] - t_idx
        return proprio, future, future_len

    def get_new_scene_idx(self, data_idx, random_scene=False):
        if random_scene:
            idx_scene = np.random.randint(0, len(scene_names), len(data_idx[0]))
            idx_demo = np.random.randint(0, 50, len(data_idx[1]))
            return idx_scene, idx_demo
        idx_rand = np.random.rand(len(data_idx[0]))
        idx_scene = np.multiply(idx_rand, self.scene_mapping_len[data_idx[0]]).astype(int)
        idx_scene = self.scene_mapping[data_idx[0], idx_scene]
        idx_demo = np.random.randint(0, 50, len(data_idx[1]))
        return idx_scene, idx_demo

    def get_history(self, batch_size=None, history_data_type='random', data_idx=None):
        if batch_size is None:
            batch_size = self.batch_size
        if self.random_len:
            hist_len = np.random.randint(1, self.max_hist_len, size=batch_size)
        else:
            hist_len = self.max_hist_len*np.ones(batch_size)
        if history_data_type == 'random':
            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)
        elif history_data_type == 'random_randscene':
            hist_type = np.random.randint(0, 2, size=batch_size)
            hist_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
            hist = self.all_states[hist_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)

            traj_idx = np.random.randint(1, self.num_traj, size=batch_size)
            traj_idx = np.outer(traj_idx, np.ones(self.max_hist_len))
            idx_rand = np.random.rand(batch_size, self.max_hist_len)
            t_idx = np.multiply(idx_rand, self.traj_len[traj_idx].cpu().numpy()).astype(int)
            hist_scene = self.all_traj[traj_idx, t_idx]
            hist[np.nonzero(hist_type == 1)[0]] = hist_scene[np.nonzero(hist_type == 1)[0]]
        elif history_data_type == 'multiscene':
            number_of_types = np.random.randint(1, 9, size=batch_size)
            type_len = (1 / number_of_types * self.max_hist_len).astype(int)
            # generate a matrix of size batch_size x max_hist_len where each row is 0 to self.max_hist_len - 1
            hist_idx = np.tile(np.arange(self.max_hist_len), (batch_size, 1))
            # shuffle each row without using a for loop
            # generate a matrix where each row is a random shuffle of the matrix number_of_types
            random_indices = np.argsort(np.random.rand(batch_size, self.max_hist_len), axis=1)
            shuffled_hist_idx = np.take_along_axis(hist_idx, random_indices, axis=1)
            hist = torch.zeros(batch_size, self.max_hist_len, self.state_dim)
            updated_idx = torch.zeros(batch_size, self.max_hist_len, self.state_dim)
            all_ones = torch.ones(batch_size, self.max_hist_len, self.state_dim)
            for i in range(8):
                update_hist = (i < number_of_types)
                update_idx = np.nonzero(update_hist)[0]
                step_idx_start = type_len * i
                step_idx_stop = type_len * (i + 1)
                step_idx_stop[number_of_types == i + 1] = self.max_hist_len
                update_type = np.random.randint(0, 4, size=update_hist.sum())

                rand_idx = np.random.choice(np.arange(self.all_states.shape[0]), size=batch_size*self.max_hist_len, replace=True)
                rand_hist = self.all_states[rand_idx, :].reshape(batch_size, self.max_hist_len, self.state_dim)
                traj_idx = np.random.randint(1, self.num_traj, size=batch_size)
                traj_idx = np.outer(traj_idx, np.ones(self.max_hist_len))
                idx_rand = np.random.rand(batch_size, self.max_hist_len)
                t_idx = np.multiply(idx_rand, self.traj_len[traj_idx].cpu().numpy()).astype(int)
                scene_hist = self.all_traj[traj_idx, t_idx]
                
                on_idx = torch.tensor(np.tile(np.arange(self.max_hist_len), (batch_size, 1)) >= step_idx_start[:,None]).to(dtype=torch.long)
                on_idx = torch.multiply(on_idx, torch.tensor(np.tile(np.arange(self.max_hist_len), (batch_size, 1)) < step_idx_stop[:,None]).to(dtype=torch.long))
                on_idx = on_idx[:,:,None].repeat(1, 1, self.state_dim)
                hist[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(rand_hist[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                hist[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(scene_hist[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type == 0)[0]]] += torch.multiply(all_ones[update_idx[np.nonzero(update_type == 0)[0]]], on_idx[update_idx[np.nonzero(update_type == 0)[0]]])
                updated_idx[update_idx[np.nonzero(update_type > 0)[0]]] += torch.multiply(all_ones[update_idx[np.nonzero(update_type > 0)[0]]], on_idx[update_idx[np.nonzero(update_type > 0)[0]]])
            b_idx = np.outer(np.arange(batch_size), np.ones(self.max_hist_len)).astype(int)
            t_idx = np.outer(np.ones(batch_size), np.arange(self.max_hist_len)).astype(int)
            hist[b_idx,t_idx,:] = hist[b_idx,shuffled_hist_idx,:]
        return hist, hist_len
    
    def normalize_data(self, data):
        return (data - self.state_mean) / self.state_std
    
    def unnormalize_data(self, data):
        return (torch.tensor(self.state_std).to(device=data.device) * data + torch.tensor(self.state_mean).to(device=data.device))





class RTG:
    def __init__(self, history_dataset, exp_reward, device, hist_feat_type='raw', hist_feat_normalizer=100, randomize_future_len=False):
        self.history_dataset = history_dataset
        self.exp_reward = exp_reward
        self.device = device
        self.hist_feat_type = hist_feat_type
        self.hist_feat_normalizer = hist_feat_normalizer
        self.randomize_future_len = randomize_future_len

    def compute_rtg(self, traj_idx, history_data_type='random', future_states=None, future_len=None):
        if future_states is None:
            future_states, future_len = self.history_dataset.get_future(traj_idx, randomize_future_len=self.randomize_future_len)
        hist, hist_len = self.history_dataset.get_history(history_data_type=history_data_type, data_idx=traj_idx)
        hist = hist.to(device=self.device)
        data_states = future_states.to(device=self.device)
        rtg, rewards, hist_cov, phi_states, phi_hist = self.exp_reward.process_batch(hist, data_states, hist_len, future_len)

        if self.hist_feat_type == 'expstate':
            hist_feat = hist_cov.reshape(hist_cov.shape[0], hist_cov.shape[1]**2) / self.hist_feat_normalizer
        elif self.hist_feat_type == 'state':
            hist_feat = self.history_dataset.unnormalize_data(hist)
            # hist_feat = hist
        elif self.hist_feat_type == 'statefeat' or self.hist_feat_type == 'statefeat_encoder':
            hist_feat = phi_hist
        hist_len = torch.tensor(hist_len, dtype=torch.long).to(device=self.device)
        future_len = future_len.to(device=self.device)
        return rtg.detach(), hist_feat.detach(), hist_len.detach(), rewards.detach(), phi_states[:,0].detach(), future_len[:,None]

     


