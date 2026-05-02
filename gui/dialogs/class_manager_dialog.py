# -*- coding: utf-8 -*-
"""
类别管理对话框
提供类别定义、导入、导出功能
"""

import os
from pathlib import Path
from typing import List

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QListWidgetItem, QLineEdit, QTextEdit,
    QMessageBox, QFileDialog, QGroupBox, QFormLayout,
    QDialogButtonBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QWidget, QFrame, QGridLayout, QMenu
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QColor, QAction

from core.logger import Logger
from ..resources import set_dialog_icon


class ClassManagerDialog(QDialog):
    """类别管理对话框"""
    
    classes_updated = Signal(list)  # 类别更新信号
    
    def __init__(self, classes: List[str], parent=None):
        super().__init__(parent)
        self.classes = list(classes) if classes else []
        self.logger = Logger()
        
        self.setWindowTitle("类别管理")
        self.setMinimumSize(600, 500)

        set_dialog_icon(self)
        self._setup_ui()
        self._refresh_class_list()
    
    def _setup_ui(self):
        """设置UI - 响应式布局"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        # 标题
        title = QLabel("🏷️ 类别管理")
        title_font = QFont()
        title_font.setPointSize(15)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # 说明
        hint = QLabel("管理数据集的类别定义，支持导入导出标签文件")
        hint.setStyleSheet("color: #888888; font-size: 12px;")
        layout.addWidget(hint)

        layout.addSpacing(8)

        # 主分割器 - 使用QSplitter实现可调整的分栏
        from PySide6.QtWidgets import QSplitter
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：类别列表
        left_panel = self._create_left_panel()
        splitter.addWidget(left_panel)

        # 右侧：编辑和操作
        right_panel = self._create_right_panel()
        splitter.addWidget(right_panel)

        # 设置初始比例
        splitter.setSizes([400, 250])
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)

        layout.addWidget(splitter, stretch=1)

        # 底部按钮
        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)

        self.import_btn = QPushButton("📥 导入")
        self.import_btn.setToolTip("从txt文件导入类别")
        self.import_btn.setFixedHeight(32)
        self.import_btn.setMinimumWidth(80)
        self.import_btn.clicked.connect(self._import_classes)
        button_layout.addWidget(self.import_btn)

        self.export_btn = QPushButton("📤 导出")
        self.export_btn.setToolTip("导出类别到txt文件")
        self.export_btn.setFixedHeight(32)
        self.export_btn.setMinimumWidth(80)
        self.export_btn.clicked.connect(self._export_classes)
        button_layout.addWidget(self.export_btn)

        button_layout.addStretch()

        self.save_btn = QPushButton("💾 保存")
        self.save_btn.setFixedHeight(32)
        self.save_btn.setMinimumWidth(100)
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #4caf50;
                color: white;
                font-weight: bold;
                border: none;
                border-radius: 4px;
                padding: 6px 16px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        self.save_btn.clicked.connect(self._save_changes)
        button_layout.addWidget(self.save_btn)

        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setFixedHeight(32)
        self.cancel_btn.setMinimumWidth(80)
        button_layout.addWidget(self.cancel_btn)

        layout.addLayout(button_layout)
    
    def _create_left_panel(self) -> QWidget:
        """创建左侧面板 - 响应式布局"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 列表标题
        list_title = QLabel("📋 类别列表")
        list_title.setStyleSheet("font-weight: bold; color: #cccccc; font-size: 12px;")
        layout.addWidget(list_title)

        # 类别表格 - 使用滚动区域包装
        from PySide6.QtWidgets import QScrollArea
        table_scroll = QScrollArea()
        table_scroll.setWidgetResizable(True)
        table_scroll.setFrameShape(QFrame.NoFrame)
        table_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.class_table = QTableWidget()
        self.class_table.setColumnCount(3)
        self.class_table.setHorizontalHeaderLabels(["ID", "名称", "操作"])
        self.class_table.horizontalHeader().setStretchLastSection(False)
        self.class_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Fixed)
        self.class_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.class_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.class_table.setColumnWidth(0, 40)
        self.class_table.setColumnWidth(2, 50)
        self.class_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.class_table.setSelectionMode(QTableWidget.SingleSelection)
        self.class_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.class_table.customContextMenuRequested.connect(self._show_context_menu)
        self.class_table.verticalHeader().setVisible(False)
        self.class_table.setMinimumHeight(150)

        table_scroll.setWidget(self.class_table)
        layout.addWidget(table_scroll, stretch=1)

        # 统计
        self.stats_label = QLabel("共 0 个类别")
        self.stats_label.setStyleSheet("color: #888888; font-size: 11px;")
        self.stats_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.stats_label)

        return panel
    
    def _create_right_panel(self) -> QWidget:
        """创建右侧面板 - 响应式布局"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 使用滚动区域包装所有内容
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setSpacing(8)
        content_layout.setContentsMargins(0, 0, 0, 0)

        # 添加新类别
        add_group = QGroupBox("➕ 添加")
        add_group.setStyleSheet("QGroupBox { font-size: 11px; font-weight: bold; }")
        add_layout = QVBoxLayout(add_group)
        add_layout.setSpacing(6)
        add_layout.setContentsMargins(8, 12, 8, 8)

        self.new_class_edit = QLineEdit()
        self.new_class_edit.setPlaceholderText("输入类别名称...")
        self.new_class_edit.setFixedHeight(28)
        self.new_class_edit.returnPressed.connect(self._add_class)
        add_layout.addWidget(self.new_class_edit)

        self.add_btn = QPushButton("添加")
        self.add_btn.setFixedHeight(28)
        self.add_btn.setStyleSheet("""
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #357abd;
            }
        """)
        self.add_btn.clicked.connect(self._add_class)
        add_layout.addWidget(self.add_btn)

        content_layout.addWidget(add_group)

        # 编辑类别
        edit_group = QGroupBox("✏️ 编辑")
        edit_group.setStyleSheet("QGroupBox { font-size: 11px; font-weight: bold; }")
        edit_layout = QVBoxLayout(edit_group)
        edit_layout.setSpacing(6)
        edit_layout.setContentsMargins(8, 12, 8, 8)

        self.edit_class_edit = QLineEdit()
        self.edit_class_edit.setPlaceholderText("选择类别进行编辑...")
        self.edit_class_edit.setFixedHeight(28)
        edit_layout.addWidget(self.edit_class_edit)

        self.update_btn = QPushButton("更新")
        self.update_btn.setFixedHeight(28)
        self.update_btn.setStyleSheet("""
            QPushButton {
                background-color: #5cb85c;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #4cae4c;
            }
        """)
        self.update_btn.clicked.connect(self._update_class)
        edit_layout.addWidget(self.update_btn)

        content_layout.addWidget(edit_group)

        # 批量操作
        batch_group = QGroupBox("📦 批量")
        batch_group.setStyleSheet("QGroupBox { font-size: 11px; font-weight: bold; }")
        batch_layout = QVBoxLayout(batch_group)
        batch_layout.setSpacing(6)
        batch_layout.setContentsMargins(8, 12, 8, 8)

        self.batch_edit = QTextEdit()
        self.batch_edit.setPlaceholderText("每行输入一个类别名称...")
        self.batch_edit.setMaximumHeight(80)
        self.batch_edit.setMinimumHeight(60)
        batch_layout.addWidget(self.batch_edit)

        self.batch_add_btn = QPushButton("批量添加")
        self.batch_add_btn.setFixedHeight(28)
        self.batch_add_btn.setStyleSheet("""
            QPushButton {
                background-color: #f0ad4e;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #ec971f;
            }
        """)
        self.batch_add_btn.clicked.connect(self._batch_add_classes)
        batch_layout.addWidget(self.batch_add_btn)

        content_layout.addWidget(batch_group)

        # 清空按钮
        self.clear_btn = QPushButton("🗑️ 清空所有")
        self.clear_btn.setFixedHeight(32)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                border: none;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #d32f2f;
            }
        """)
        self.clear_btn.clicked.connect(self._clear_all_classes)
        content_layout.addWidget(self.clear_btn)

        content_layout.addStretch()

        scroll.setWidget(content_widget)
        layout.addWidget(scroll)

        return panel
    
    def _refresh_class_list(self):
        """刷新类别列表"""
        self.class_table.setRowCount(len(self.classes))
        
        for i, class_name in enumerate(self.classes):
            # ID
            id_item = QTableWidgetItem(str(i))
            id_item.setTextAlignment(Qt.AlignCenter)
            id_item.setFlags(id_item.flags() & ~Qt.ItemIsEditable)
            self.class_table.setItem(i, 0, id_item)
            
            # 名称
            name_item = QTableWidgetItem(class_name)
            self.class_table.setItem(i, 1, name_item)
            
            # 删除按钮 - 使用容器确保正确显示
            btn_container = QWidget()
            btn_layout = QHBoxLayout(btn_container)
            btn_layout.setContentsMargins(2, 2, 2, 2)
            btn_layout.setSpacing(0)
            btn_layout.setAlignment(Qt.AlignCenter)

            delete_btn = QPushButton("✕")
            delete_btn.setToolTip("删除此类别")
            delete_btn.setFixedSize(24, 24)
            delete_btn.setStyleSheet("""
                QPushButton {
                    background-color: #f44336;
                    color: white;
                    border: none;
                    border-radius: 3px;
                    font-weight: bold;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #d32f2f;
                }
            """)
            delete_btn.clicked.connect(lambda checked, idx=i: self._delete_class(idx))
            btn_layout.addWidget(delete_btn)

            self.class_table.setCellWidget(i, 2, btn_container)
        
        # 更新统计
        self.stats_label.setText(f"共 {len(self.classes)} 个类别")
    
    def _add_class(self):
        """添加新类别"""
        class_name = self.new_class_edit.text().strip()
        
        if not class_name:
            QMessageBox.warning(self, "提示", "请输入类别名称")
            return
        
        if class_name in self.classes:
            QMessageBox.warning(self, "提示", f"类别 '{class_name}' 已存在")
            return
        
        self.classes.append(class_name)
        self._refresh_class_list()
        self.new_class_edit.clear()
        
        # 滚动到新添加的行
        self.class_table.scrollToBottom()
    
    def _update_class(self):
        """更新选中的类别"""
        row = self.class_table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "提示", "请先选择一个类别")
            return
        
        new_name = self.edit_class_edit.text().strip()
        
        if not new_name:
            QMessageBox.warning(self, "提示", "请输入新的类别名称")
            return
        
        if new_name in self.classes and self.classes[row] != new_name:
            QMessageBox.warning(self, "提示", f"类别 '{new_name}' 已存在")
            return
        
        self.classes[row] = new_name
        self._refresh_class_list()
        self.edit_class_edit.clear()
        
        # 保持选中状态
        if row < self.class_table.rowCount():
            self.class_table.selectRow(row)
    
    def _delete_class(self, index: int):
        """删除类别"""
        class_name = self.classes[index]
        
        reply = QMessageBox.question(
            self,
            "确认删除",
            f"确定要删除类别 '{class_name}' 吗？\n\n"
            "注意：删除类别后，使用该类别ID的标注将需要重新分配类别。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.classes.pop(index)
            self._refresh_class_list()
    
    def _batch_add_classes(self):
        """批量添加类别"""
        text = self.batch_edit.toPlainText().strip()
        
        if not text:
            QMessageBox.warning(self, "提示", "请输入类别名称")
            return
        
        new_classes = [c.strip() for c in text.split('\n') if c.strip()]
        
        if not new_classes:
            QMessageBox.warning(self, "提示", "未找到有效的类别名称")
            return
        
        # 过滤已存在的类别
        added_count = 0
        skipped_count = 0
        
        for class_name in new_classes:
            if class_name not in self.classes:
                self.classes.append(class_name)
                added_count += 1
            else:
                skipped_count += 1
        
        self._refresh_class_list()
        self.batch_edit.clear()
        
        msg = f"成功添加 {added_count} 个类别"
        if skipped_count > 0:
            msg += f"，跳过 {skipped_count} 个已存在的类别"
        
        QMessageBox.information(self, "完成", msg)
    
    def _clear_all_classes(self):
        """清空所有类别"""
        if not self.classes:
            QMessageBox.information(self, "提示", "当前没有类别")
            return
        
        reply = QMessageBox.question(
            self,
            "确认清空",
            f"确定要清空所有 {len(self.classes)} 个类别吗？\n\n"
            "此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self.classes.clear()
            self._refresh_class_list()
            QMessageBox.information(self, "完成", "所有类别已清空")
    
    def _import_classes(self):
        """从文件导入类别"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择标签文件",
            "",
            "文本文件 (*.txt);;所有文件 (*.*)"
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            # 解析类别
            imported_classes = []
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # 支持两种格式：
                # 1. 每行一个类别名称
                # 2. ID 类别名称（空格分隔）
                parts = line.split(maxsplit=1)
                if len(parts) == 2 and parts[0].isdigit():
                    # 格式：ID 类别名称
                    class_name = parts[1]
                else:
                    # 格式：类别名称
                    class_name = line
                
                if class_name and class_name not in imported_classes:
                    imported_classes.append(class_name)
            
            if not imported_classes:
                QMessageBox.warning(self, "提示", "文件中未找到有效的类别")
                return
            
            # 询问是否替换或追加
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("导入方式")
            msg_box.setText(f"找到 {len(imported_classes)} 个类别，请选择导入方式：")
            msg_box.setInformativeText(
                "替换：用导入的类别替换当前所有类别\n"
                "追加：将导入的类别添加到现有类别之后"
            )
            
            replace_btn = msg_box.addButton("替换", QMessageBox.ActionRole)
            append_btn = msg_box.addButton("追加", QMessageBox.ActionRole)
            cancel_btn = msg_box.addButton("取消", QMessageBox.RejectRole)
            
            msg_box.exec()
            
            if msg_box.clickedButton() == replace_btn:
                self.classes = imported_classes
                QMessageBox.information(
                    self, 
                    "完成", 
                    f"已用导入的 {len(imported_classes)} 个类别替换原有类别"
                )
            elif msg_box.clickedButton() == append_btn:
                added = 0
                skipped = 0
                for cls in imported_classes:
                    if cls not in self.classes:
                        self.classes.append(cls)
                        added += 1
                    else:
                        skipped += 1
                
                msg = f"成功追加 {added} 个类别"
                if skipped > 0:
                    msg += f"，跳过 {skipped} 个已存在的类别"
                QMessageBox.information(self, "完成", msg)
            else:
                return
            
            self._refresh_class_list()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导入失败: {str(e)}")
    
    def _export_classes(self):
        """导出类别到文件"""
        if not self.classes:
            QMessageBox.warning(self, "提示", "当前没有类别可导出")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "保存标签文件",
            "classes.txt",
            "文本文件 (*.txt);;所有文件 (*.*)"
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                for i, class_name in enumerate(self.classes):
                    f.write(f"{i} {class_name}\n")
            
            QMessageBox.information(
                self, 
                "完成", 
                f"成功导出 {len(self.classes)} 个类别到:\n{file_path}"
            )
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")
    
    def _show_context_menu(self, position):
        """显示右键菜单"""
        row = self.class_table.rowAt(position.y())
        if row < 0:
            return
        
        self.class_table.selectRow(row)
        
        menu = QMenu(self)
        
        edit_action = QAction("✏️ 编辑", self)
        edit_action.triggered.connect(lambda: self._start_edit_row(row))
        menu.addAction(edit_action)
        
        delete_action = QAction("🗑️ 删除", self)
        delete_action.triggered.connect(lambda: self._delete_class(row))
        menu.addAction(delete_action)
        
        menu.addSeparator()
        
        move_up_action = QAction("⬆️ 上移", self)
        move_up_action.triggered.connect(lambda: self._move_class(row, -1))
        move_up_action.setEnabled(row > 0)
        menu.addAction(move_up_action)
        
        move_down_action = QAction("⬇️ 下移", self)
        move_down_action.triggered.connect(lambda: self._move_class(row, 1))
        move_down_action.setEnabled(row < len(self.classes) - 1)
        menu.addAction(move_down_action)
        
        menu.exec(self.class_table.mapToGlobal(position))
    
    def _start_edit_row(self, row: int):
        """开始编辑行"""
        class_name = self.classes[row]
        self.edit_class_edit.setText(class_name)
        self.edit_class_edit.setFocus()
        self.edit_class_edit.selectAll()
    
    def _move_class(self, index: int, direction: int):
        """移动类别位置"""
        new_index = index + direction
        
        if new_index < 0 or new_index >= len(self.classes):
            return
        
        # 交换位置
        self.classes[index], self.classes[new_index] = \
            self.classes[new_index], self.classes[index]
        
        self._refresh_class_list()
        self.class_table.selectRow(new_index)
    
    def _save_changes(self):
        """保存更改"""
        self.classes_updated.emit(self.classes)
        self.accept()
    
    def get_classes(self) -> List[str]:
        """获取类别列表"""
        return self.classes
