/*
 Navicat Premium Dump SQL

 Source Server         : coffee
 Source Server Type    : SQLite
 Source Server Version : 3045000 (3.45.0)
 Source Schema         : main

 Target Server Type    : SQLite
 Target Server Version : 3045000 (3.45.0)
 File Encoding         : 65001

 Date: 05/02/2026 21:22:11
*/

PRAGMA foreign_keys = false;

-- ----------------------------
-- Table structure for daily_prices
-- ----------------------------
DROP TABLE IF EXISTS "daily_prices";
CREATE TABLE daily_prices (
            date DATE PRIMARY KEY,
            close REAL,
            volume INTEGER
        );

PRAGMA foreign_keys = true;
