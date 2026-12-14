on run argv
	set launchTTY to item 1 of argv
	set exitMarker to item 2 of argv
	tell application id "com.apple.Terminal"
		repeat 20 times
			try
				repeat with launchWindow in windows
					repeat with launchTab in tabs of launchWindow
						set tabTTY to tty of launchTab
						if (tabTTY is launchTTY or tabTTY is "" or tabTTY is missing value) and contents of launchTab contains exitMarker then
							if not busy of launchTab then
								if (count of tabs of launchWindow) is 1 then
									close launchWindow
								else
									close launchTab
								end if
								return
							end if
						end if
					end repeat
				end repeat
			on error errorMessage number errorCode
				if errorCode is not -1728 then return
			end try
			delay 0.2
		end repeat
	end tell
end run
