"""sd.cpp-webui - application wiring and launch logic."""

import argparse
import json
import os
import sys
import warnings

import gradio as gr

from modules.extensions.loader import load_extensions
from modules.extensions.ui import render_extension_tabs, render_extensions_info
from modules.interfaces.common.gallery_tab import (
    cpy_2_any2video_btn,
    cpy_2_img2img_btn,
    cpy_2_imgedit_btn,
    cpy_2_txt2img_btn,
    cpy_2_upscale_btn,
    def_page,
    gallery,
    gallery_block,
    gallery_manager,
    info_params,
    page_num_select,
    path_info,
    txt2img_ctrl,
)
from modules.interfaces.common.models_tab import models_block
from modules.interfaces.common.settings_tab import restart_btn, settings_block
from modules.settings import ConfigManager
from modules.ui.constants import FIELDS, SAMPLERS, SCHEDULERS
from modules.utils.sdcpp_utils import restart_server
from modules.utils.ui_events import GALLERY_CSS, RESYNC_JS


def _is_within(real_path: str, base_real_path: str) -> bool:
    """Return True iff `real_path` equals or is a descendant of `base_real_path`.

    Compares inode identity (st_dev, st_ino) of each ancestor rather than
    string prefixes, so it is correct on case-insensitive filesystems
    (macOS APFS, Windows NTFS), case-sensitive filesystems (Linux ext4,
    case-sensitive APFS), across Unicode NFD/NFC differences, through
    symlinks, across bind mounts and mount points, across Windows drive
    letters, with trailing separators, and with non-existent suffixes.

    `real_path` and `base_real_path` are expected to be absolute and
    already passed through os.path.realpath.
    """
    try:
        base_stat = os.stat(base_real_path)
    except OSError:
        # Base does not exist: nothing can be within it.
        return False

    current = real_path
    while True:
        try:
            if os.path.samestat(os.stat(current), base_stat):
                return True
        except OSError:
            # Component absent or unreadable; keep walking upward —
            # a shallower ancestor may still match.
            pass

        parent = os.path.dirname(current)
        if parent == current:          # reached the root / drive root
            return False
        current = parent


def build_page_js(scheme: str):
    """On-page-load JS: forces the color scheme and resyncs the
    generation outputs when the page becomes visible again.
    Gradio dark mode is a 'dark' class on <body> (light/dark CSS vars
    are both served), so no reload is needed."""
    scheme = str(scheme or 'system').lower()
    if scheme == 'dark':
        action = "document.body.classList.add('dark');"
    elif scheme == 'light':
        action = "document.body.classList.remove('dark');"
    else:
        action = ""
    return f"function refresh() {{\n    {action}\n{RESYNC_JS}}}"


warnings.filterwarnings("ignore", message=".*HTTP_422_UNPROCESSABLE_ENTITY.*")

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
config = ConfigManager()

theme = config.get('def_theme')


def create_copy_fn(tab_id: str, fields: list | None = None) -> callable:
    """
    Creates a function that switches to a specific tab
    and passes through its arguments.

    Args:
        tab_id (str): The ID of the selected tab.

    Returns:
        A function suitable for a Gradio .click() event.
    """
    def copy_fn(*args):
        # The first return value switches the tab,
        # the rest are the passed-through arguments.
        values = args
        if fields:
            values = []
            for name, value in zip(fields, args):
                if name == 'sampling' and value not in SAMPLERS:
                    value = config.get('def_sampling')
                elif name == 'scheduler' and value not in SCHEDULERS:
                    value = config.get('def_scheduler')
                values.append(value)
        return [gr.Tabs(selected=tab_id), *values]
    return copy_fn


def copy_to_imgedit(width, height, path_info):
    gallery_path = [path_info] if path_info else []
    return [gr.Tabs(selected="imgedit"), width, height, gallery_path]


def lazy_load_gallery(is_loaded, page, ctrl):
    if is_loaded:
        # If already loaded, return existing values (do nothing)
        return (
            gr.skip(), gr.skip(), True
        )

    results = gallery_manager.reload_gallery(page, ctrl)

    return *results, True


def get_allowed_paths(config_data, base_path: str) -> list:
    """Parses config to find allowed external or linked directories."""
    allowed_paths = []
    dirs = [
        val for key, val in config_data.items()
        if key.endswith('_dir') and key != 'ext_dir'
        and isinstance(val, str) and val
    ]

    base_real_path = os.path.realpath(base_path)

    for path in dirs:
        expanded_path = os.path.expanduser(path)
        abs_path = os.path.abspath(expanded_path)

        # STRIP TRAILING SLASHES: islink() is False for paths ending in a separator
        is_link = os.path.islink(abs_path.rstrip(os.sep))

        real_path = os.path.realpath(abs_path)
        is_external = not _is_within(real_path, base_real_path)

        if is_link or is_external:
            allowed_paths.append(abs_path)
            if real_path != abs_path:
                allowed_paths.append(real_path)

    unique_paths = list(set(allowed_paths))
    if unique_paths:
        print("Allowing external/linked directories:")
        for p in unique_paths:
            print(f" - {p}")
        print()
    return unique_paths


def load_credentials(filepath: str = "credentials.json"):
    """
    Loads usernames and passwords from a JSON file.
    Expected format: {"username1": "password1", "username2": "password2"}
    """
    try:
        if os.path.exists(filepath):
            with open(filepath) as file:
                data = json.load(file)

            # Gradio expects auth to be a list of tuples:
            # [("user", "pass"), ...]
            return list(data.items())
        else:
            print(f"Credentials file '{filepath}' not found.")
            return None
    except Exception as e:
        print(f"Error reading credentials: {e}")
        return None


def build_launch_args(
    listen: bool, share: bool, autostart: bool, credentials: bool
) -> dict:

    launch_args = {}

    if listen:
        launch_args["server_name"] = "0.0.0.0"
    if share:
        launch_args["share"] = True
    if autostart:
        launch_args["inbrowser"] = True

    if credentials:
        auth_data = load_credentials()
        if auth_data:
            print(f"Secure mode enabled with {len(auth_data)} users.")
            launch_args["auth"] = auth_data
        else:
            print("ERROR: Secure mode requested but no valid credentials were loaded.")
            print("Refusing to launch without authentication. Fix or create credentials.json and retry.")
            sys.exit(1)

    return launch_args


def load_tab_modules(server):
    """Import the active mode's tab modules and return them as a dict.

    Must be called before entering the main block's context: each tab
    module builds its own gr.Blocks at import, and a gr.Blocks built
    inside an active Blocks context gets merged into that context's
    tree, breaking the layout. Only the active mode's tabs are built.
    """
    if server:
        from modules.interfaces.server import (
            any2video_tab,
            img2img_tab,
            imgedit_tab,
            txt2img_tab,
            upscale_tab,
        )
        return dict(t2i=txt2img_tab, i2i=img2img_tab, ie=imgedit_tab,
                    v2v=any2video_tab, up=upscale_tab)
    from modules.interfaces.cli import (
        any2video_tab,
        convert_tab,
        img2img_tab,
        imgedit_tab,
        txt2img_tab,
        upscale_tab,
    )
    return dict(t2i=txt2img_tab, i2i=img2img_tab, ie=imgedit_tab,
                v2v=any2video_tab, up=upscale_tab, cvt=convert_tab)


def render_server_ui(m):
    t2i, i2i, ie, v2v, up = m['t2i'], m['i2i'], m['ie'], m['v2v'], m['up']
    gr.Markdown("# <center>sd.cpp-webui - server</center>")
    with gr.Tabs() as tabs:
        with gr.TabItem("txt2img", id="txt2img"):
            t2i.txt2img_server_block.render()
        with gr.TabItem("img2img", id="img2img"):
            i2i.img2img_server_block.render()
        with gr.TabItem("imgedit", id="imgedit"):
            ie.imgedit_server_block.render()
        with gr.TabItem("any2video", id="any2video"):
            v2v.any2video_server_block.render()
        with gr.TabItem("Gallery", id="gallery") as gallery_tab:
            gallery_block.render()
        with gr.TabItem("Upscaler", id="upscale"):
            up.upscale_server_block.render()
        with gr.TabItem("Models", id="models"):
            models_block.render()
        render_extension_tabs()
        with gr.TabItem("Settings", id="settings"):
            settings_block.render()
        render_extensions_info()

    return tabs, gallery_tab, {
        't2i': t2i.txt2img_server_params,
        'i2i': i2i.img2img_server_params,
        'i2i_inp': i2i.img_inp_img2img_server,
        'ie_width': ie.width_imgedit_server,
        'ie_height': ie.height_imgedit_server,
        'ie_ref': ie.ref_img_imgedit_server,
        'v2v': v2v.any2video_server_params,
        'v2v_inp': v2v.img_inp_any2video_server,
        'up': up.img_inp_upscale_server,
    }


def render_cli_ui(m):
    t2i, i2i, ie, v2v, up, cvt = (
        m['t2i'], m['i2i'], m['ie'], m['v2v'], m['up'], m['cvt'])
    gr.Markdown("# <center>sd.cpp-webui - cli</center>")
    with gr.Tabs() as tabs:
        with gr.TabItem("txt2img", id="txt2img"):
            t2i.txt2img_block.render()
        with gr.TabItem("img2img", id="img2img"):
            i2i.img2img_block.render()
        with gr.TabItem("imgedit", id="imgedit"):
            ie.imgedit_block.render()
        with gr.TabItem("any2video", id="any2video"):
            v2v.any2video_block.render()
        with gr.TabItem("Gallery", id="gallery") as gallery_tab:
            gallery_block.render()
        with gr.TabItem("Upscaler", id="upscale"):
            up.upscale_block.render()
        with gr.TabItem("Checkpoint Converter", id="convert"):
            cvt.convert_block.render()
        with gr.TabItem("Models", id="models"):
            models_block.render()
        render_extension_tabs()
        with gr.TabItem("Settings", id="settings"):
            settings_block.render()
        render_extensions_info()

    return tabs, gallery_tab, {
        't2i': t2i.txt2img_params,
        'i2i': i2i.img2img_params,
        'i2i_inp': i2i.img_inp_img2img,
        'ie_width': ie.width_imgedit,
        'ie_height': ie.height_imgedit,
        'ie_ref': ie.ref_img_imgedit,
        'v2v': v2v.any2video_params,
        'v2v_inp': v2v.img_inp_any2video,
        'up': up.img_inp_upscale,
    }


def bind_ui_events(tabs, gallery_tab, gallery_loaded_state, ui):
    common_inputs = [info_params[f] for f in FIELDS]

    gallery_tab.select(
        fn=lazy_load_gallery,
        inputs=[gallery_loaded_state, def_page, txt2img_ctrl],
        outputs=[
            gallery, page_num_select, gallery_loaded_state
        ]
    )

    t2i_params = ui['t2i']
    i2i_params = ui['i2i']
    i2i_inp = ui['i2i_inp']
    ie_width = ui['ie_width']
    ie_height = ui['ie_height']
    ie_ref = ui['ie_ref']
    v2v_params = ui['v2v']
    v2v_inp = ui['v2v_inp']

    # Copy data from gallery image to txt2img.
    cpy_2_txt2img_btn.click(
        create_copy_fn("txt2img", FIELDS),
        inputs=common_inputs,
        outputs=[tabs] + [t2i_params[f] for f in FIELDS]
    )
    # Copy data from gallery image to img2img.
    cpy_2_img2img_btn.click(
        create_copy_fn("img2img", FIELDS + ['input_image']),
        inputs=common_inputs + [path_info],
        outputs=[tabs] + [i2i_params[f] for f in FIELDS] + [i2i_inp]
    )
    # Copy data from gallery image to imgedit
    cpy_2_imgedit_btn.click(
        copy_to_imgedit,
        inputs=[info_params['width'], info_params['height'], path_info],
        outputs=[tabs, ie_width, ie_height, ie_ref]
    )
    # Copy data from gallery image to any2video.
    cpy_2_any2video_btn.click(
        create_copy_fn("any2video", FIELDS + ['input_image']),
        inputs=common_inputs + [path_info],
        outputs=[tabs] + [v2v_params[f] for f in FIELDS] + [v2v_inp]
    )
    cpy_2_upscale_btn.click(
        create_copy_fn("upscale"),
        inputs=[path_info],
        outputs=[tabs, ui['up']]
    )

    restart_btn.click(
        fn=restart_server,
        inputs=[],
        outputs=[]
    )


def sdcpp_launch(
    server: bool = False, listen: bool = False,
    share: bool = False, autostart: bool = False,
    credentials: bool = False, insecure_dir: bool = False
):
    """Logic for launching sdcpp based on arguments"""
    launch_args = build_launch_args(listen, share, autostart, credentials)
    page_js = build_page_js(config.get('def_color_scheme'))

    if insecure_dir:
        launch_args["allowed_paths"] = get_allowed_paths(
            config.data, os.path.abspath(os.getcwd())
        )

    # Must happen before entering the main block's context; see
    # load_tab_modules for why. The .render() calls stay inside it.
    tab_modules = load_tab_modules(server)

    with gr.Blocks(
        title="sd.cpp-webui"
    ) as sdcpp:

        gallery_loaded_state = gr.State(value=False)

        if server:
            tabs, gallery_tab, ui = render_server_ui(tab_modules)
        else:
            tabs, gallery_tab, ui = render_cli_ui(tab_modules)

        bind_ui_events(tabs, gallery_tab, gallery_loaded_state, ui)

    # Pass the arguments to sdcpp.launch with argument unpacking
    sdcpp.launch(
        css="footer {visibility: hidden}" + GALLERY_CSS,
        theme=theme or "default", js=page_js,
        **launch_args
    )


def main():
    """Main"""
    if os.environ.get('SDCPP_IS_RESTART') == 'true':
        print("\n" + "="*60)
        print(" SERVER RESTARTED SUCCESSFULLY")
        print(" Please refresh your web browser to apply the changes.")
        print("="*60 + "\n")

        del os.environ['SDCPP_IS_RESTART']

    parser = argparse.ArgumentParser(
        prog='main.py',
        description='Process optional arguments', allow_abbrev=False
    )
    parser.add_argument(
        '--server',
        action='store_true',
        help='Run stable-diffusion.cpp\'s server mode'
    )
    parser.add_argument(
        '--listen',
        action='store_true',
        help='Listen on 0.0.0.0'
    )
    parser.add_argument(
        '--share',
        action='store_true',
        help="Share sd.cpp-webui online with a link"
    )
    parser.add_argument(
        '--autostart',
        action='store_true',
        help='Automatically launch in a new browser tab'
    )
    parser.add_argument(
        '--credentials',
        action='store_true',
        help='Enable password protection using credentials.json'
    )
    parser.add_argument(
        '--allow-insecure-dir',
        action='store_true',
        help='Allows the usage of external or linked directories based on config.json'
    )
    parser.add_argument(
        '--extensions',
        action='store_true',
        help='Enable extensions: install their requirements and load '
             'them from the extensions folder'
    )
    args = parser.parse_args()

    load_extensions(config)

    sdcpp_launch(
        args.server, args.listen, args.share, args.autostart,
        args.credentials, args.allow_insecure_dir
    )
