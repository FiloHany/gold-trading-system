import sys
import os
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                           QHBoxLayout, QPushButton, QLabel, QComboBox, 
                           QLineEdit, QTabWidget, QFrame, QGridLayout,
                           QSpinBox, QDoubleSpinBox, QMessageBox, QTextEdit,
                           QScrollArea)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QPalette, QColor, QTextCursor
import MetaTrader5 as mt5
import logging
from datetime import datetime
import json

class QTextEditLogger(logging.Handler):
    def __init__(self, log_widget):
        super().__init__()
        self.log_widget = log_widget
        self.setFormatter(logging.Formatter('%(message)s'))

    def emit(self, record):
        msg = self.format(record)
        self.log_widget.add_log(msg, record.levelname)

# Setup logging
logging.basicConfig(
    filename=f'trading_app_{datetime.now().strftime("%Y%m%d")}.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class TradingWorker(QThread):
    """Worker thread for running the trading bot"""
    update_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)
    
    def __init__(self, model_version, mt5_config):
        super().__init__()
        self.model_version = model_version
        self.mt5_config = mt5_config
        self.is_running = True
        
    def run(self):
        try:
            # Initialize MT5
            if not mt5.initialize():
                self.error_signal.emit("Failed to initialize MT5")
                return
                
            # Login to MT5
            if not mt5.login(
                login=int(self.mt5_config['login']),
                password=self.mt5_config['password'],
                server=self.mt5_config['server']
            ):
                self.error_signal.emit("Failed to login to MT5")
                return
                
            self.update_signal.emit("Successfully connected to MT5")
            
            # Import the selected model version
            if self.model_version == "Version 1":
                from Auto_trade import main_trading_loop
            elif self.model_version == "Version 2":
                from Auto_trade_v2 import main_trading_loop
            elif self.model_version == "Version 3":
                from Auto_trade_v3 import main_trading_loop
                
            # Run the trading loop
            self.update_signal.emit(f"Starting {self.model_version}")
            main_trading_loop()
            
        except Exception as e:
            self.error_signal.emit(f"Error: {str(e)}")
        finally:
            mt5.shutdown()
            
    def stop(self):
        self.is_running = False
        self.quit()

class ModernButton(QPushButton):
    """Custom styled button"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setMinimumHeight(40)
        self.setFont(QFont('Arial', 10))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

class SettingsFrame(QFrame):
    """Frame for MT5 connection settings"""
    def __init__(self):
        super().__init__()
        self.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        self.setup_ui()
        
    def setup_ui(self):
        layout = QGridLayout()
        
        # MT5 Settings
        layout.addWidget(QLabel("MT5 Login:"), 0, 0)
        self.login_input = QLineEdit()
        layout.addWidget(self.login_input, 0, 1)
        
        layout.addWidget(QLabel("MT5 Password:"), 1, 0)
        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        layout.addWidget(self.password_input, 1, 1)
        
        layout.addWidget(QLabel("MT5 Server:"), 2, 0)
        self.server_input = QLineEdit()
        layout.addWidget(self.server_input, 2, 1)
        
        # Trading Parameters
        layout.addWidget(QLabel("Lot Size:"), 3, 0)
        self.lot_size = QDoubleSpinBox()
        self.lot_size.setRange(0.01, 10.0)
        self.lot_size.setValue(0.25)
        self.lot_size.setSingleStep(0.01)
        layout.addWidget(self.lot_size, 3, 1)
        
        layout.addWidget(QLabel("Take Profit (pips):"), 4, 0)
        self.tp_pips = QSpinBox()
        self.tp_pips.setRange(10, 1000)
        self.tp_pips.setValue(30)
        layout.addWidget(self.tp_pips, 4, 1)
        
        # Save/Load buttons
        save_btn = ModernButton("Save Settings")
        save_btn.clicked.connect(self.save_settings)
        layout.addWidget(save_btn, 5, 0)
        
        load_btn = ModernButton("Load Settings")
        load_btn.clicked.connect(self.load_settings)
        layout.addWidget(load_btn, 5, 1)
        
        self.setLayout(layout)
        
    def save_settings(self):
        settings = {
            'login': self.login_input.text(),
            'password': self.password_input.text(),
            'server': self.server_input.text(),
            'lot_size': self.lot_size.value(),
            'tp_pips': self.tp_pips.value()
        }
        
        try:
            with open('trading_settings.json', 'w') as f:
                json.dump(settings, f)
            QMessageBox.information(self, "Success", "Settings saved successfully!")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to save settings: {str(e)}")
            
    def load_settings(self):
        try:
            with open('trading_settings.json', 'r') as f:
                settings = json.load(f)
                
            self.login_input.setText(str(settings.get('login', '')))
            self.password_input.setText(settings.get('password', ''))
            self.server_input.setText(settings.get('server', ''))
            self.lot_size.setValue(float(settings.get('lot_size', 0.25)))
            self.tp_pips.setValue(int(settings.get('tp_pips', 30)))
            
            QMessageBox.information(self, "Success", "Settings loaded successfully!")
        except FileNotFoundError:
            QMessageBox.information(self, "Info", "No saved settings found.")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load settings: {str(e)}")
            
    def get_settings(self):
        return {
            'login': self.login_input.text(),
            'password': self.password_input.text(),
            'server': self.server_input.text(),
            'lot_size': self.lot_size.value(),
            'tp_pips': self.tp_pips.value()
        }

class LogViewer(QWidget):
    """Widget for displaying logs with formatting"""
    def __init__(self):
        super().__init__()
        self.setup_ui()
        
    def setup_ui(self):
        layout = QVBoxLayout()
        
        # Create log display area
        self.log_display = QTextEdit()
        self.log_display.setReadOnly(True)
        self.log_display.setFont(QFont('Consolas', 10))
        self.log_display.setMinimumHeight(300)
        
        # Style the log display
        self.log_display.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #ffffff;
                border: 1px solid #3d3d3d;
                border-radius: 4px;
                padding: 8px;
            }
        """)
        
        # Add clear button
        clear_button = ModernButton("Clear Logs")
        clear_button.clicked.connect(self.clear_logs)
        
        layout.addWidget(self.log_display)
        layout.addWidget(clear_button)
        self.setLayout(layout)
        
    def add_log(self, message, level="INFO"):
        color = {
            "INFO": "#ffffff",
            "WARNING": "#ffd700",
            "ERROR": "#ff4444",
            "SUCCESS": "#00ff00"
        }.get(level, "#ffffff")
        
        self.log_display.moveCursor(QTextCursor.MoveOperation.End)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f'<span style="color: #888888">[{timestamp}]</span> <span style="color: {color}">{message}</span><br>'
        self.log_display.insertHtml(formatted_message)
        self.log_display.moveCursor(QTextCursor.MoveOperation.End)
        
    def clear_logs(self):
        self.log_display.clear()

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gold Trading System")
        self.setMinimumSize(800, 600)
        self.setup_ui()
        self.setup_logging()
        self.trading_worker = None
        
    def setup_ui(self):
        # Create central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Create tab widget
        tabs = QTabWidget()
        
        # Trading tab
        trading_tab = QWidget()
        trading_layout = QVBoxLayout()
        
        # Model selection
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Select Trading Model:"))
        self.model_selector = QComboBox()
        self.model_selector.addItems(["Version 1", "Version 2", "Version 3"])
        model_layout.addWidget(self.model_selector)
        trading_layout.addLayout(model_layout)
        
        # Settings frame
        self.settings_frame = SettingsFrame()
        trading_layout.addWidget(self.settings_frame)
        
        # Control buttons
        button_layout = QHBoxLayout()
        self.start_button = ModernButton("Start Trading")
        self.start_button.clicked.connect(self.start_trading)
        button_layout.addWidget(self.start_button)
        
        self.stop_button = ModernButton("Stop Trading")
        self.stop_button.clicked.connect(self.stop_trading)
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.stop_button)
        
        trading_layout.addLayout(button_layout)
        
        # Status display
        self.status_label = QLabel("Status: Not running")
        trading_layout.addWidget(self.status_label)
        
        trading_tab.setLayout(trading_layout)
        tabs.addTab(trading_tab, "Trading")
        
        # Logs tab
        self.log_viewer = LogViewer()
        tabs.addTab(self.log_viewer, "Logs")
        
        # Add tabs to main layout
        layout.addWidget(tabs)
        
    def setup_logging(self):
        # Add UI logger handler
        log_handler = QTextEditLogger(self.log_viewer)
        log_handler.setLevel(logging.INFO)
        logging.getLogger().addHandler(log_handler)
        
        # Log initial message
        logging.info("Trading application started")
        
    def start_trading(self):
        # Validate settings
        settings = self.settings_frame.get_settings()
        if not all([settings['login'], settings['password'], settings['server']]):
            QMessageBox.warning(self, "Error", "Please fill in all MT5 connection details!")
            return
            
        # Create and start worker thread
        self.trading_worker = TradingWorker(
            self.model_selector.currentText(),
            settings
        )
        self.trading_worker.update_signal.connect(self.update_status)
        self.trading_worker.error_signal.connect(self.handle_error)
        self.trading_worker.start()
        
        # Update UI
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.status_label.setText("Status: Starting...")
        self.log_viewer.add_log("Trading system starting...", "INFO")
        
    def stop_trading(self):
        if self.trading_worker:
            self.trading_worker.stop()
            self.trading_worker = None
            
        # Update UI
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status_label.setText("Status: Stopped")
        self.log_viewer.add_log("Trading system stopped", "WARNING")
        
    def update_status(self, message):
        self.status_label.setText(f"Status: {message}")
        self.log_viewer.add_log(message, "INFO")
        
    def handle_error(self, error_message):
        QMessageBox.critical(self, "Error", error_message)
        self.log_viewer.add_log(error_message, "ERROR")
        self.stop_trading()
        
    def closeEvent(self, event):
        self.stop_trading()
        event.accept()

def main():
    # Create the application
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create dark palette
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.WindowText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ToolTipBase, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.ToolTipText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Text, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
    palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.black)
    
    app.setPalette(palette)
    
    # Create and show the main window
    window = MainWindow()
    window.show()
    
    # Start the event loop
    sys.exit(app.exec())

if __name__ == "__main__":
    main() 