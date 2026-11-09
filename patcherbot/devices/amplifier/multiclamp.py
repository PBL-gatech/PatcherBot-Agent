"""
### Ported from Clamper
## configure_board and acquire() are unused here

Basic Interface to the MultiClamp 700A and 700B amplifiers.

Note that the MultiClamp Commander has to be running in order to use the device.

For each of the two channels, we have:
* command (I or V)
* primary
* secondary
* scope
There is also a scope trigger (in the rear)

Gains: actually these are additional gains

"""
from __future__ import print_function
import ctypes
import functools
import logging
import os
import threading
import traceback
import time

from patcherbot.devices.amplifier.amplifier import Amplifier

__all__ = ['MultiClampChannel', 'MultiClamp', 'MultiClampAmplifier']

NO_ERROR = 6000

primary_signal_VC_index = {'I' : 0,
                           'V' : 1,
                           'Ve' : 2, # pipette potential
                           '100V' : 3, # Not sure what this is
                           'Vext' : 4,
                           'Aux1' : 5,
                           'Aux2': 6}

primary_signal_IC_index = {'V' : 7,
                           'I' : 8,
                           'Ic' : 9, # command current
                           '100V' : 10,
                           'Iext' : 11,
                           'Aux1' : 12,
                           'Aux2' : 13}

primary_signal_index = {'V' : primary_signal_VC_index,
                        'I' : primary_signal_IC_index}

secondary_signal_VC_index = {'I' : 0,
                             'V' : 1,
                             'Ve' : 2,
                             '100V' : 3, # Not sure what this is
                             'Vext' : 4,
                             'Aux1' : 5,
                             'Aux2': 6}

secondary_signal_IC_index = {'V' : 7,
                             'I' : 8,
                             'Ic' : 9, # command current
                             'Ve' : 10,
                             '100V' : 11,
                             'Iext' : 12,
                             'Aux1' : 13,
                             'Aux2' : 14}

secondary_signal_index = {'V' : secondary_signal_VC_index,
                          'I': secondary_signal_IC_index}

def needs_select(func):
    """
    Decorator for all methods of `MultiClamp` that need to select the device
    first (only calls `Multiclamp.select_amplifier` if the respective device is
    not already the selected device).
    
    Args:
        func (callable): The method to wrap.

    Returns:
        callable: Wrapped method that selects the amplifier if not already selected.
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwds):
        # One lock for every channel: selecting a channel and then talking to
        # it must not interleave with another thread doing the same.
        with MultiClampChannel.dll_lock:
            if not MultiClampChannel.selected_device == self:
                self.select_amplifier()
            return func(self, *args, **kwds)
    return wrapper


def _identify_amplifier(model, serial, port, device, channel):
    """
    Return a dictionary with the identifying information for a MultiClamp
    device, based on the values filled in by ``MCCMSG_FindFirstMultiClamp``/
    ``MCCMSG_FindNextMultiClamp``. For a 700A device, returns the port, the
    device number and the channel; for a 700B device, returns the serial number
    and the channel. In all cases, the dictionary contains the `model` key with
    `700A` or `700B` as a value.
    
    Args:
        model (ctypes.c_uint): Device model code (0=700A, 1=700B).
        serial (ctypes.c_char_p): Serial number buffer (700B only).
        port (ctypes.c_uint): Port number (700A only).
        device (ctypes.c_uint): Device number (700A only).
        channel (ctypes.c_uint): Channel number.

    Returns:
        dict: Dictionary containing model, channel, and either port/device (700A)
              or serial (700B).

    Raises:
        AssertionError: If the model code is unknown.
    """
    if model.value == 0:  # 700A
        logging.info(('Found a MultiClamp 700A (Port: {}  Device: {}  '
                      'Channel: {})').format(port.value, device.value,
                                             channel.value))
        return {'model': '700A', 'port': port.value, 'device': device.value,
                'channel': channel.value}
    elif model.value == 1:  # 700B
        logging.info(('Found a MultiClamp 700B (Serial number: {}  '
                      'Channel: {})').format(serial.value, channel.value))
        return {'model': '700B', 'serial': serial.value,
                'channel': channel.value}
    else:
        raise AssertionError('Unknown model')


class MultiClamp(object):
    """
    Device representing a MultiClamp amplifier with two channels or more.

    Args:
        channels: List of MultiClampChannel objects. If None, a 2-channel
                  amplifier is assumed.
    """
    def __init__(self, *channels):
        self.channel = channels
        if len(channels) == 0: # assumes a 2-channel multiclamp
            for i in range(2):
                self.channel.append(MultiClampChannel(channel = i+1))

    def configure_board(self, theboard, primary = None, secondary = None, command = None):
        '''
        Configure an acquisition board.

        Args:
            theboard: Board object.
            primary (list, optional): Connection names for primary signals.
            secondary (list, optional): Connection names for secondary signals.
            command (list, optional): Connection names for command signals.
        '''
        self.board = theboard
        self.primary = primary
        self.secondary = secondary
        self.command = command

    def acquire(self, *inputs, **outputs):
        '''
        Send commands and acquire signals.

        Args:
            inputs
                A list of input variables to acquire. From: V1, I1, Ve1, V2, I2, etc (electrode potential)
            outputs
                A dictionary of commands. From: V1, I1, V2, I2...
        '''
        # Switch the mode
        # Sets the signals
        # Get the gains
        # Adjust the gains on the board
        pass

class MultiClampChannel(Amplifier):
    """
    Device representing a MultiClamp amplifier channel (i.e., one amplifier with
    two channels is represented by two devices).
    
    Parameters
    ----------
    kwds
        Enough information to uniquely identify the device. If there is a single
        device, no information is needed. If there is a single amplifier with
        two channels, only the channel number (e.g. ``channel=1``) is needed.
        If there are multiple amplifiers, they can be identified via their port/
        device number (700A) or using their serial number (700B).
    """
    # The path where ``AxMultiClampMsg.dll`` is located
    dll_path = r'C:\\Program Files\\Molecular Devices\\MultiClamp 700B Commander\\3rd Party Support\AxMultiClampMsg'
    # A list of all present devices
    all_devices = None
    # The currently selected device
    selected_device = None
    # Serializes calls to the MultiClamp DLL across channels and threads
    dll_lock = threading.RLock()
    # One DLL message handler shared by every channel. The DLL remembers the
    # Commander windows found by FindFirst/FindNext per handler, and
    # SelectMultiClamp only works on a handler that did that search; a fresh
    # handler per channel fails with "MultiClamp Commander is not open".
    _shared_dll = None
    _shared_handle = None
    _handle_users = 0

    def __init__(self, **kwds):
        self.last_error = ctypes.c_int(NO_ERROR)
        self.error_msg = ctypes.create_string_buffer(256)
        self.identification = kwds
        with MultiClampChannel.dll_lock:
            if MultiClampChannel._shared_handle is None:
                self.dll = ctypes.WinDLL(os.path.join(MultiClampChannel.dll_path,
                                                      'AxMultiClampMsg.dll'))
                self.msg_handler = self.dll.MCCMSG_CreateObject(ctypes.byref(self.last_error))
                self.check_error(fail=True)
                MultiClampChannel._shared_dll = self.dll
                MultiClampChannel._shared_handle = self.msg_handler
                MultiClampChannel.selected_device = None
                # Search with the handler that will do the selecting.
                MultiClampChannel.all_devices = self.find_amplifiers()
            else:
                self.dll = MultiClampChannel._shared_dll
                self.msg_handler = MultiClampChannel._shared_handle
            MultiClampChannel._handle_users += 1
            try:
                self._init_selected()
            except Exception:
                self.close()
                raise

    def _init_selected(self):
        """Select this channel and set its initial gains (holds dll_lock)."""
        self.select_amplifier()

        # Sets the gains: depends on the headstage (feedback resistor)
        volt = 1.
        mV = 1e-3
        nA = 1e-9
        self.gain = {'V': 10*mV/mV,
                      'I': 0.5*volt/nA,
                      'Ic': 2.5*volt/nA,  # command current
                      'Ve': 1*mV/mV,
                      'Vext' : 50*mV/mV,
                      '100V': 500*mV/mV,
                      'Iext': 2.5*volt/nA,
                      'Aux1': None,
                      'Aux2': None}

        # Sets the gains on the amplifier (maybe to be done for each mode)
        self.set_primary_signal_gain(1.)
        self.set_secondary_signal_gain(1.)

    def configure_board(self, theboard, primary = None, secondary = None, command = None):
        '''
        Configure an acquisition board.

        Args:
            theboard
                Board object.
            primary (str, optional):
                A connection name on the board for the primary signal.
            secondary (str, optional):
                A connection name on the board for the secondary signal.
            command (str, optional)
                A connection name on the board for the command signal.
        '''
        self.board = theboard
        self.primary = primary
        self.secondary = secondary
        self.command = command

    def acquire(self, *inputs, **outputs):
        '''
        Send commands and acquire signals.

        Args:
            inputs
                A list of input variables to acquire. From: V, I, Ve (electrode potential)
                A maximum of two inputs.
            outputs
                A dictionary of commands. From: V, I.
                Only one command!
        
        Returns:
            Output from the acquisition board.

        Raises:
            IndexError: If more than two inputs or more than one output are provided.
        '''
        # A few checks
        if len(inputs)>2:
            raise IndexError("Not more than two signals can be measured.")
        if len(outputs)!=1:
            raise IndexError('Only one command signal can be passed.')

        # Switch the mode and set the gain of the command
        outputname = outputs.keys()[0]
        if outputname == 'I':
            self.current_clamp()
        elif outputname == 'V':
            self.voltage_clamp()
        else:
            raise IndexError("Output command must be I or V.")

        # Set the gains on the amplifier
        self.set_primary_signal_gain(1.)
        self.set_secondary_signal_gain(1.)

        # Set the signals and gains
        # TODO: possibly switch primary and secondary depending on the signal name
        self.set_primary_signal(primary_signal_index[outputname][inputs[0]])
        self.board.gain[self.primary] = self.gain[inputs[0]]
        if len(inputs) == 2:
            self.set_secondary_signal(secondary_signal_index[outputname][inputs[1]])
            self.board.gain[self.secondary] = self.gain[inputs[1]]

        # Set the output gain on the board
        if outputname == 'I':
            self.board.gain[self.command] = self.gain['Ic']
        elif outputname == 'V':
            self.board.gain[self.command] = self.gain['Vext']

        board_inputs = ['primary', 'secondary'][:len(inputs)] # could be just secondary too
        return self.board.acquire(*board_inputs, command = outputs[outputname])

    def check_error(self, fail=False):
        """
        Check the error code of the last command.

        Args:
            fail (bool):
                If ``False`` (the default), any error will give rise to a warning;
                if ``True``, any error will give rise to an `IOError`.

        Raises:
            IOError: If fail=True and an error occurred.
        """
        if self.last_error.value != NO_ERROR:
            # Get the error text
            self.dll.MCCMSG_BuildErrorText(self.msg_handler,
                                           self.last_error,
                                           self.error_msg,
                                           ctypes.c_uint(256))
            full_error = ('An error occurred while communicating with the '
                          'MultiClamp amplifier: {}'.format(self.error_msg.value))
            if fail:
                raise IOError(full_error)
            else:
                logging.warn(full_error)
                for line in traceback.extract_stack():
                    print(line) # so that we know what happened
            # Reset the error code
            self.last_error.value = NO_ERROR

    def find_amplifiers(self):
        """
        Return a list of all amplifier devices (each described by a dictionary,
        see `_identifiy_amplifier`).
        
        Returns:
            amplifiers (list[dict]):
                A list of all detected amplifier devices.
        """
        model = ctypes.c_uint()
        port = ctypes.c_uint()
        device = ctypes.c_uint()
        channel = ctypes.c_uint()
        serial = ctypes.create_string_buffer(16)
        devices = []
        if self.dll.MCCMSG_FindFirstMultiClamp(self.msg_handler,
                                               ctypes.byref(model),
                                               serial,
                                               ctypes.c_uint(16),  # buffer size
                                               ctypes.byref(port),
                                               ctypes.byref(device),
                                               ctypes.byref(channel),
                                               ctypes.byref(self.last_error)):
            devices.append(_identify_amplifier(model, serial, port, device,
                                               channel))
        else:
            self.check_error()
        while self.dll.MCCMSG_FindNextMultiClamp(self.msg_handler,
                                                 ctypes.byref(model),
                                                 serial,
                                                 ctypes.c_uint(16),  # buffer size
                                                 ctypes.byref(port),
                                                 ctypes.byref(device),
                                                 ctypes.byref(channel),
                                                 ctypes.byref(self.last_error)):
            devices.append(_identify_amplifier(model, serial, port, device,
                                               channel))
        return devices

    def select_amplifier(self):
        """
        Select the current amplifier (will be called automatically when
        executing command such as `MultiClamp.voltage_clamp`.

        Raises:
            RuntimeError: If no matching device or multiple matching devices found.
        """
        multiclamps = []
        for multiclamp in MultiClampChannel.all_devices:
            if all(multiclamp.get(key, None) == value
                   for key, value in self.identification.items()):
                multiclamps.append(multiclamp)
        if len(multiclamps) == 0:
            raise RuntimeError('No device identified via {} found. Multiclamp commander not running?'.format(self.identification))
        elif len(multiclamps) > 1:
            raise RuntimeError('{} devices identified via {} found'.format(len(multiclamps),
                                                                           self.identification))
        multiclamp = multiclamps[0]
        if multiclamp['model'] == '700A':
            model = ctypes.c_uint(0)
            serial = None
            port = ctypes.c_uint(multiclamp['port'])
            device = ctypes.c_uint(multiclamp['device'])
            channel = ctypes.c_uint(multiclamp['channel'])
        elif multiclamp['model'] == '700B':
            model = ctypes.c_uint(1)
            serial = multiclamp['serial']
            port = None
            device = None
            channel = ctypes.c_uint(multiclamp['channel'])

        if not self.dll.MCCMSG_SelectMultiClamp(self.msg_handler,
                                                model,
                                                serial,
                                                port,
                                                device,
                                                channel,
                                                ctypes.byref(self.last_error)):
            self.check_error(fail=True)
        MultiClampChannel.selected_device = self

    def start_patch(self, pulse_amplitude=1e-2, pulse_frequency=1e-2): # Not clear what the units are for frequency
        '''
        Initialize the patch clamp procedure (in bath)

        Args:
            pulse_amplitude (float, optional): Amplitude of repeated test pulses. Default is 0.01 (units depend on device settings).
            pulse_frequency (float, optional): Frequency of repeated test pulses. Default is 0.01 (units unclear, likely Hz).
        '''
        # Set in voltage clamp
        self.voltage_clamp()

        # Disable resistance metering (because of pulses)
        self.switch_resistance_meter(False)

        # Disable pulses
        self.switch_pulses(False)

        # Compensate pipette
        self.auto_slow_compensation()
        self.auto_fast_compensation()

        # Set pulse frequency and amplitude
        self.set_pulses_amplitude(pulse_amplitude)
        self.set_pulses_frequency(pulse_frequency)

        # Set zap duration
        self.set_zap_duration(25)  # us

        # Automatic offset
        self.auto_pipette_offset()

        # Set holding potential
        # self.switch_holding(True)
        # self.set_holding(0)
        
    def resistance(self):
        '''
        Returns resistance

        Raises:
            RuntimeError: Always raised; use DAQ resistance instead.
        '''
        raise RuntimeError('Resistance not implemented for MultiClamp -- Use DAQ resistance instead.')

    def stop_patch(self):
        '''
        Stops patch clamp procedure
        '''
        # Disable resistance metering
        self.switch_resistance_meter(False)
        # Disable holding
        self.switch_holding(False)
        # Disable pulses
        self.switch_pulses(False)

    # **** Signal settings ****

    @needs_select
    def set_primary_signal(self, signal):
        """
        Set the primary signal of the amplifier.

        Args:
            signal (int): Index of the primary signal to set.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetPrimarySignal(self.msg_handler,
                                                ctypes.c_uint(signal),
                                                ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_primary_signal(self):
        """
        Get the current primary signal of the amplifier.

        Returns:
            int: Index of the currently selected primary signal.

        Raises:
            IOError: If the DLL command fails.
        """
        res = ctypes.c_uint(0)
        if not self.dll.MCCMSG_GetPrimarySignal(self.msg_handler,
                                                ctypes.byref(res),
                                                ctypes.byref(self.last_error)):
            self.check_error()
        return res.value

    @needs_select
    def set_primary_signal_gain(self, gain):
        """
        Set the gain of the primary signal.

        Args:
            gain (float): Gain value to set.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetPrimarySignalGain(self.msg_handler,
                                                    ctypes.c_double(gain),
                                                    ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_primary_signal_gain(self):
        """
        Get the gain of the primary signal.

        Returns:
            float: Current primary signal gain.

        Raises:
            IOError: If the DLL command fails.
        """
        gain = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetPrimarySignalGain(self.msg_handler,
                                                    ctypes.byref(gain),
                                                    ctypes.byref(self.last_error)):
            self.check_error()
        return gain.value

    @needs_select
    def set_primary_signal_lpf(self, lpf):
        """
        Set the low-pass filter (LPF) of the primary signal.

        Args:
            lpf (float): Low-pass filter frequency.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetPrimarySignalLPF(self.msg_handler,
                                                   ctypes.c_double(lpf),
                                                   ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_primary_signal_hpf(self, hpf):
        """
        Set the high-pass filter (HPF) of the primary signal.

        Args:
            hpf (float): High-pass filter frequency.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetPrimarySignalHPF(self.msg_handler,
                                                   ctypes.c_double(hpf),
                                                   ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_secondary_signal(self, signal):
        """
        Set the secondary signal of the amplifier.

        Args:
            signal (int): Index of the secondary signal to set.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetSecondarySignal(self.msg_handler,
                                                  ctypes.c_uint(signal),
                                                  ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_secondary_signal(self, signal):
        """
        Get the current secondary signal.

        Args:
            signal (int): Index of the secondary signal to query.

        Returns:
            int: Index of the currently selected secondary signal.

        Raises:
            IOError: If the DLL command fails.
        """
        res = ctypes.c_uint(signal)
        if not self.dll.MCCMSG_GetSecondarySignal(self.msg_handler,
                                                  ctypes.byref(res),
                                                  ctypes.byref(self.last_error)):
            self.check_error()
        return res.value

    @needs_select
    def set_secondary_signal_lpf(self, lpf):
        """
        Set the low-pass filter (LPF) of the secondary signal.

        Args:
            lpf (float): Low-pass filter frequency.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetSecondarySignalLPF(self.msg_handler,
                                                     ctypes.c_double(lpf),
                                                     ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_secondary_signal_gain(self, gain):
        """
        Set the gain of the secondary signal.

        Args:
            gain (float): Gain value to set.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetSecondarySignalGain(self.msg_handler,
                                                      ctypes.c_double(gain),
                                                      ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_secondary_signal_gain(self):
        """
        Get the gain of the secondary signal.

        Returns:
            float: Current secondary signal gain.

        Raises:
            IOError: If the DLL command fails.
        """
        gain = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetSecondarySignalGain(self.msg_handler,
                                                    ctypes.byref(gain),
                                                    ctypes.byref(self.last_error)):
            self.check_error()
        return gain.value

    # **** Recording modes ****

    @needs_select
    def voltage_clamp(self):
        """
        Switch the amplifier to voltage-clamp mode.

        Raises:
            IOError: If the DLL command fails.
        """
        # MCCMSG_MODE_VCLAMP = 0
        # logging.info('Switching to voltage clamp in multiclamp.py')
        if not self.dll.MCCMSG_SetMode(self.msg_handler, ctypes.c_uint(0),
                                       ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def current_clamp(self):
        """
        Switch the amplifier to current-clamp mode.

        Raises:
            IOError: If the DLL command fails.
        """
        # MCCMSG_MODE_ICLAMP = 1
        if not self.dll.MCCMSG_SetMode(self.msg_handler, ctypes.c_uint(1),
                                       ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select # I=0
    def null_current(self):
        """
        Switch the amplifier to zero-current (I=0) mode.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetMode(self.msg_handler, ctypes.c_uint(2),
                                       ctypes.byref(self.last_error)):
            self.check_error()

    # **** Voltage clamp ****
    @needs_select
    def switch_holding(self, enable): # True if voltage is clamped
        """
        Enable or disable voltage holding.

        Args:
            enable (bool): True to enable voltage holding, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetHoldingEnable(self.msg_handler,
                                                ctypes.c_bool(enable),
                                                ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_holding(self, value): # Voltage-clamp or current-clamp holding  value
        """
        Set the holding voltage or current.

        Args:
            value (float): Holding voltage (V) or current (A).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetHolding(self.msg_handler,
                                          ctypes.c_double(value),
                                          ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_holding(self):
        """
        Get the current holding voltage or current.

        Returns:
            float: Current holding voltage or current.

        Raises:
            IOError: If the DLL command fails.
        """
        holding = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetHolding(self.msg_handler,
                                          ctypes.byref(holding),
                                          ctypes.byref(self.last_error)):
            self.check_error()
        return holding.value

    # **** Compensation ****

    @needs_select
    def get_fast_compensation_capacitance(self):
        """
        Get the fast compensation capacitance.

        Returns:
            float: Fast compensation capacitance (F).

        Raises:
            IOError: If the DLL command fails.
        """
        capacitance = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetFastCompCap(self.msg_handler,
                                              ctypes.byref(capacitance),
                                              ctypes.byref(self.last_error)):
            self.check_error()
        return capacitance

    @needs_select
    def set_fast_compensation_capacitance(self, capacitance):
        """
        Set the fast compensation capacitance.

        Args:
            capacitance (float): Fast compensation capacitance (F).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetFastCompCap(self.msg_handler,
                                              ctypes.c_double(capacitance),
                                              ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def auto_fast_compensation(self):
        """
        Automatically apply fast capacitance compensation.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_AutoFastComp(self.msg_handler,
                                            ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_slow_compensation_capacitance(self):
        """
        Get the slow compensation capacitance.

        Returns:
            float: Slow compensation capacitance (F).

        Raises:
            IOError: If the DLL command fails.
        """
        capacitance = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetSlowCompCap(self.msg_handler,
                                              ctypes.byref(capacitance),
                                              ctypes.byref(self.last_error)):
            self.check_error()
        return capacitance

    @needs_select
    def set_slow_compensation_capacitance(self, capacitance):
        """
        Set the slow compensation capacitance.

        Args:
            capacitance (float): Slow compensation capacitance (F).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetSlowCompCap(self.msg_handler,
                                              ctypes.c_double(capacitance),
                                              ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def auto_slow_compensation(self):
        """
        Automatically apply slow capacitance compensation.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_AutoSlowComp(self.msg_handler,
                                            ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def auto_pipette_offset(self):
        """
        Automatically set pipette offset.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_AutoPipetteOffset(self.msg_handler,
                                                 ctypes.byref(self.last_error)):
            self.check_error()
    @needs_select
    def set_neutralization_enable(self, state):
        """
        Enable or disable capacitance neutralization.

        Args:
            state (bool): True to enable, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetNeutralizationEnable(self.msg_handler,
                                                      ctypes.c_bool(state),
                                                      ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_neutralization_capacitance(self, capacitance):
        """
        Set the neutralization capacitance.

        Args:
            capacitance (float): Neutralization capacitance (F).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetNeutralizationCap(self.msg_handler,
                                                    ctypes.c_double(capacitance),
                                                    ctypes.byref(self.last_error)):
            self.check_error()


    def set_bridge_balance(self, state):
        """
        Enable or disable bridge balance.

        Args:
            state (bool): True to enable bridge balance, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetBridgeBalEnable(self.msg_handler, ctypes.c_bool(state),
                                                 ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_bridge_resistance(self):
        """
        Enable or disable bridge balance.

        Args:
            state (bool): True to enable bridge balance, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        resistance = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetBridgeBalResist(self.msg_handler,
                                                 ctypes.byref(resistance),
                                                 ctypes.byref(self.last_error)):
            self.check_error()
        return resistance.value

    @needs_select
    def auto_bridge_balance(self):
        """
        Automatically balance the bridge and return the resistance.

        Returns:
            float: Measured bridge resistance (Ohm) after auto-balancing.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_AutoBridgeBal(self.msg_handler,
                                                 ctypes.byref(self.last_error)):
            self.check_error()
        return self.get_bridge_resistance()

    # **** Zap ****
    @needs_select
    def zap(self):
        """
        Deliver a zap pulse.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_Zap(self.msg_handler,
                                   ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_zap_duration(self, duration):
        """
        Set the duration of the zap pulse.

        Args:
            duration (float): Zap duration (microseconds).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetZapDuration(self.msg_handler,
                                              ctypes.c_double(duration),
                                              ctypes.byref(self.last_error)):
            self.check_error()

    # **** Measuring V and R ****
    @needs_select
    def get_meter_value(self):
        """
        Get the current meter value.

        Returns:
            float: Meter reading (units depend on the meter channel).

        Raises:
            IOError: If the DLL command fails.
        """
        value = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetMeterValue(self.msg_handler,
                                             ctypes.byref(value),
                                             ctypes.c_uint(2), # "uMeterID" --> channel id?
                                             ctypes.byref(self.last_error)):
            self.check_error()
        return value.value

    @needs_select
    def switch_resistance_meter(self, enable):
        """
        Enable or disable the resistance meter.

        Args:
            enable (bool): True to enable, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetMeterResistEnable(self.msg_handler,
                                                    ctypes.c_bool(enable),
                                                    ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def resistance_meter_state(self):
        """
        Get the current state of the resistance meter.

        Returns:
            bool: True if the resistance meter is enabled, False otherwise.

        Raises:
            IOError: If the DLL command fails.
        """
        # On/off state
        enable = ctypes.c_bool(False)
        if not self.dll.MCCMSG_GetMeterResistEnable(self.msg_handler,
                                                    ctypes.byref(enable),
                                                    ctypes.byref(self.last_error)):
            self.check_error()
        return enable.value

    # **** Repeated pulses ****
    @needs_select
    def switch_pulses(self, enable):
        """
        Enable or disable repeated test pulses.

        Args:
            enable (bool): True to enable pulses, False to disable.

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetTestSignalEnable(self.msg_handler,
                                                   ctypes.c_bool(enable),
                                                   ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def set_pulses_amplitude(self, amplitude):
        """
        Set the amplitude of repeated test pulses.

        Args:
            amplitude (float): Pulse amplitude (V or A, depending on mode).

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetTestSignalAmplitude(self.msg_handler,
                                                      ctypes.c_double(amplitude),
                                                      ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_pulses_amplitude(self):
        """
        Get the amplitude of repeated test pulses.

        Returns:
            float: Pulse amplitude (V or A).

        Raises:
            IOError: If the DLL command fails.
        """
        amplitude = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetTestSignalAmplitude(self.msg_handler,
                                                      ctypes.byref(amplitude),
                                                      ctypes.byref(self.last_error)):
            self.check_error()
        return amplitude.value

    @needs_select
    def set_pulses_frequency(self, frequency):
        """
        Set the frequency of repeated test pulses.

        Args:
            frequency (float): Pulse frequency (Hz).

        Returns:
            None

        Raises:
            IOError: If the DLL command fails.
        """
        if not self.dll.MCCMSG_SetTestSignalFrequency(self.msg_handler,
                                                      ctypes.c_double(frequency),
                                                      ctypes.byref(self.last_error)):
            self.check_error()

    @needs_select
    def get_pulses_frequency(self):
        """
        Get the frequency of repeated test pulses.

        Returns:
            float: Pulse frequency (Hz).

        Raises:
            IOError: If the DLL command fails.
        """
        frequency = ctypes.c_double(0.)
        if not self.dll.MCCMSG_GetTestSignalFrequency(self.msg_handler,
                                                      ctypes.byref(frequency),
                                                      ctypes.byref(self.last_error)):
            self.check_error()
        return frequency.value

    def close(self):
        """Release this channel; the shared handler goes when the last one closes."""
        with MultiClampChannel.dll_lock:
            if self.msg_handler is None:
                return
            self.msg_handler = None
            if MultiClampChannel.selected_device is self:
                MultiClampChannel.selected_device = None
            MultiClampChannel._handle_users -= 1
            if MultiClampChannel._handle_users <= 0:
                self.dll.MCCMSG_DestroyObject(MultiClampChannel._shared_handle)
                MultiClampChannel._shared_dll = None
                MultiClampChannel._shared_handle = None
                MultiClampChannel._handle_users = 0
                # Search again on the next connection.
                MultiClampChannel.all_devices = None


class MultiClampAmplifier(object):
    """
    One MultiClamp amplifier serving several pipettes, one headstage each.

    Parameters
    ----------
    channels
        MultiClamp channel number for each pipette, in pipette order: entry n
        is pipette_n's channel. ``[1, 2]`` drives pipette_0 through channel 1
        and pipette_1 through channel 2 (MultiClamp channels count from 1).
    identification
        Extra identification passed to every channel (e.g. ``serial=...``)
        when more than one amplifier is connected.
    """
    def __init__(self, channels=(1, 2), **identification):
        # The rig config loader turns numeric lists into numpy float arrays, so
        # normalise to plain ints before any truth test (``not array`` raises).
        if isinstance(channels, (int, float)):
            channels = [channels]
        self.channels = [int(channel) for channel in channels]
        if not self.channels:
            raise ValueError("MultiClampAmplifier needs at least one channel")
        self.headstages = []
        for channel in self.channels:
            try:
                headstage = MultiClampChannel(channel=channel, **identification)
            except Exception as exc:
                self.close()
                raise RuntimeError(f"MultiClamp channel {channel}: {exc}") from exc
            # Lets callers recognise headstages of the same physical amplifier.
            headstage.shared_amplifier = self
            self.headstages.append(headstage)

    def for_pipette(self, pipette_key):
        """The headstage (MultiClampChannel) that drives ``pipette_key``."""
        from patcherbot.utils.pipette_keys import pipette_index
        index = pipette_index(pipette_key)
        if index is None or not 0 <= index < len(self.headstages):
            raise KeyError(f"No MultiClamp channel configured for {pipette_key!r}; "
                           f"channels per pipette: {self.channels}")
        return self.headstages[index]

    def close(self):
        for headstage in self.headstages:
            headstage.close()



'''
//==============================================================================================
// Function parameters
//==============================================================================================

// Parameters for MCCMSG_FindFirstMultiClamp(), MCCMSG_FindNextMultiClamp() and MCCMSG_SelectMultiClamp()
// uModel filled in / or puModel filled out as:
const int MCCMSG_HW_TYPE_MC700A                         = 0;
const int MCCMSG_HW_TYPE_MC700B                         = 1;

// Parameters for MCCMSG_SetMode() and MCCMSG_GetMode()
// uModeID filled in / or puModeID filled out as:
const UINT MCCMSG_MODE_VCLAMP                           = 0;
const UINT MCCMSG_MODE_ICLAMP                           = 1;
const UINT MCCMSG_MODE_ICLAMPZERO                       = 2;

// Parameters for MCCMSG_QuickSelectButton()
// uButtonID filled in as:
const UINT MCCMSG_QSB_1                                 = 0;
const UINT MCCMSG_QSB_2                                 = 1;
const UINT MCCMSG_QSB_3                                 = 2;

// Parameters for MCCMSG_SetPrimarySignal(), MCCMSG_SetPrimarySignal()
// uSignalID filled in / or puSignalID filled out as:
const UINT MCCMSG_PRI_SIGNAL_VC_MEMBCURRENT             = 0;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_VC_MEMBPOTENTIAL           = 1;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_VC_PIPPOTENTIAL            = 2;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_VC_100XACMEMBPOTENTIAL     = 3;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_VC_EXTCMDPOTENTIAL         = 4;  // 700B only
const UINT MCCMSG_PRI_SIGNAL_VC_AUXILIARY1              = 5;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_VC_AUXILIARY2              = 6;  // 700B only

const UINT MCCMSG_PRI_SIGNAL_IC_MEMBPOTENTIAL           = 7;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_IC_MEMBCURRENT             = 8;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_IC_CMDCURRENT              = 9;  // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_IC_100XACMEMBPOTENTIAL     = 10; // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_IC_EXTCMDCURRENT           = 11; // 700B only
const UINT MCCMSG_PRI_SIGNAL_IC_AUXILIARY1              = 12; // 700B and 700A
const UINT MCCMSG_PRI_SIGNAL_IC_AUXILIARY2              = 13; // 700B only

// Parameters for MCCMSG_SetSecondarySignal(), MCCMSG_SetSecondarySignal()
// uSignalID filled in / or puSignalID filled out as:
const UINT MCCMSG_SEC_SIGNAL_VC_MEMBCURRENT             = 0;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_VC_MEMBPOTENTIAL           = 1;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_VC_PIPPOTENTIAL            = 2;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_VC_100XACMEMBPOTENTIAL     = 3;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_VC_EXTCMDPOTENTIAL         = 4;  // 700B only
const UINT MCCMSG_SEC_SIGNAL_VC_AUXILIARY1              = 5;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_VC_AUXILIARY2              = 6;  // 700B only

const UINT MCCMSG_SEC_SIGNAL_IC_MEMBPOTENTIAL           = 7;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_IC_MEMBCURRENT             = 8;  // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_IC_CMDCURRENT              = 9;  //          700A only
const UINT MCCMSG_SEC_SIGNAL_IC_PIPPOTENTIAL            = 10; // 700B only
const UINT MCCMSG_SEC_SIGNAL_IC_100XACMEMBPOTENTIAL     = 11; // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_IC_EXTCMDCURRENT           = 12; // 700B only
const UINT MCCMSG_SEC_SIGNAL_IC_AUXILIARY1              = 13; // 700B and 700A
const UINT MCCMSG_SEC_SIGNAL_IC_AUXILIARY2              = 14; // 700B only

// Parameters for MCCMSG_GetMeterValue()
const UINT MCCMSG_METER1                                = 0;  // 700B
const UINT MCCMSG_METER2                                = 1;  // 700B
const UINT MCCMSG_METER3                                = 2;  // 700B
const UINT MCCMSG_METER4                                = 3;  // 700B
'''
