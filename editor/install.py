# /// script
# requires-python = ">=3.12"
# dependencies = ["pywin32==311"]
# ///
# Adds ex6 to the start menu, with "New folder..." in its taskbar right-click menu. Run: `uv run editor/install.py`
# Windows doesn't let scripts pin to the taskbar: in the start menu, right-click ex6 -> Pin to taskbar.
# Run again if this folder moves.

import os
import shutil
from pathlib import Path

import pythoncom
from win32com.propsys import propsys, pscon
from win32com.shell import shell

HERE = Path(__file__).resolve().parent
APP_ID = "ex6.editor"  # same in editor.py: groups the windows under the pinned icon


def make_link():
    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink)
    link.SetPath(shutil.which("uvw"))
    link.SetArguments(f'run --gui-script "{HERE / "editor.py"}" --pick')
    link.SetWorkingDirectory(str(Path.home()))
    link.SetIconLocation(str(HERE / "ex6.ico"), 0)
    return link


def set_property(link, key, value):
    store = link.QueryInterface(propsys.IID_IPropertyStore)
    store.SetValue(key, propsys.PROPVARIANTType(value))
    store.Commit()


def add_to_start_menu():
    link = make_link()
    set_property(link, pscon.PKEY_AppUserModel_ID, APP_ID)
    path = Path(os.environ["APPDATA"], "Microsoft/Windows/Start Menu/Programs/ex6.lnk")
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(str(path), 0)
    print(f"Created {path}")


def set_right_click_menu():
    """Windows stores this per app id, so once is enough."""
    link = make_link()
    set_property(link, pscon.PKEY_Title, "New folder...")
    tasks = pythoncom.CoCreateInstance(shell.CLSID_EnumerableObjectCollection, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IObjectCollection)
    tasks.AddObject(link)
    menu = pythoncom.CoCreateInstance(shell.CLSID_DestinationList, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_ICustomDestinationList)
    menu.SetAppID(APP_ID)
    menu.BeginList()
    menu.AddUserTasks(tasks)
    menu.CommitList()


add_to_start_menu()
set_right_click_menu()
print("Now right-click ex6 in the start menu -> Pin to taskbar")
